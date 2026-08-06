# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

from dataclasses import replace

import torch
from torch import nn

from nestynet.adaptors.adaptors import LAProvider


def _as_output_matrix(t):
    if t is None:
        return None
    return t.unsqueeze(-1) if t.ndim == 1 else t


def _as_row_matrix(t):
    if t is None:
        return None
    return t.unsqueeze(0) if t.ndim == 1 else t


def _as_hessian_batch(t):
    if t is None:
        return None
    return t.unsqueeze(0) if t.ndim == 2 else t


def _slice_by_output_axis(t, *, start, size, total_outputs):
    if t is None:
        return None
    if t.ndim == 4:
        if t.size(1) in (1, size):
            return t
        if t.size(1) == total_outputs:
            return t[:, start:start + size]
    if t.ndim == 2:
        if t.size(1) in (1, size):
            return t
        if t.size(1) == total_outputs:
            return t[:, start:start + size]
    return t


def _leaf_trace_cache(parent_cache, leaf_cache, *, start, size):
    total_outputs = int(parent_cache["O"])
    trace_projection = _slice_by_output_axis(
        parent_cache.get("trace_projection"), start=start, size=size, total_outputs=total_outputs
    )
    sample_weights = _slice_by_output_axis(
        parent_cache.get("sample_weights"), start=start, size=size, total_outputs=total_outputs
    )

    if trace_projection is None and sample_weights is None:
        return leaf_cache

    merged = dict(leaf_cache)
    if trace_projection is not None:
        merged["trace_projection"] = trace_projection
    if sample_weights is not None:
        merged["sample_weights"] = sample_weights
    return merged


def _contract_trace_tensor(H, projection):
    if H.ndim == 2:
        return H
    if projection is None:
        return H.diagonal(0, -2, -1).sum(-1)

    proj = projection
    if proj.ndim == 3:
        proj = proj.unsqueeze(1)

    if H.ndim == 3:
        return (H * proj.squeeze(1)).sum(dim=(-1, -2))

    if H.ndim == 4:
        if proj.size(1) == 1 and H.size(1) != 1:
            proj = proj.expand(H.size(0), H.size(1), H.size(2), H.size(3))
        return (H * proj).sum(dim=(-1, -2))

    raise RuntimeError(f"Unexpected Hessian tensor shape {tuple(H.shape)}")


def _projected_weight_tensor(cache, w):
    x = cache["x"]
    B, Nx = int(x.shape[0]), int(x.shape[1])

    if w.ndim == 1:
        w = w.view(B, 1)

    proj = cache.get("trace_projection", None)
    if proj is None:
        proj = torch.eye(Nx, device=x.device, dtype=x.dtype).view(1, 1, Nx, Nx)
        proj = proj.expand(B, w.size(1), Nx, Nx)
    else:
        proj = torch.as_tensor(proj, device=x.device, dtype=x.dtype)
        if proj.ndim == 3:
            proj = proj.unsqueeze(1)
        if proj.size(1) == 1 and w.size(1) != 1:
            proj = proj.expand(B, w.size(1), Nx, Nx)
        elif proj.size(1) != w.size(1):
            raise RuntimeError(
                f"trace_projection bad output axis {tuple(proj.shape)} for weight shape {tuple(w.shape)}"
            )

    return w.unsqueeze(-1).unsqueeze(-1) * proj


def _leaf_trace_value(leaf, cache):
    fn = getattr(leaf, "grad_grad_trace_from_cache", None)
    if callable(fn):
        return _as_output_matrix(fn(cache, out_dim=None))

    gg = getattr(leaf, "grad_grad", None)
    if callable(gg):
        H = gg(cache, out_dim=None)
        return _as_output_matrix(_contract_trace_tensor(H, cache.get("trace_projection", None)))

    f = _as_output_matrix(cache["f"])
    return f.new_zeros(f.shape[0], f.shape[1])


def _leaf_trace_jvp(leaf, cache, v, out_dim=None):
    fn = getattr(leaf, "grad_grad_trace_analytic_jvp_from_cache", None)
    if callable(fn):
        return fn(cache, v, out_dim=out_dim)

    gg = getattr(leaf, "grad_grad_analytic_jvp_from_cache", None)
    if callable(gg):
        H = gg(cache, v, out_dim=out_dim)
        return _contract_trace_tensor(H, cache.get("trace_projection", None))

    raise AttributeError(f"{type(leaf).__name__} has no trace-JVP implementation")


def _leaf_trace_vjp(leaf, cache, w, out_dim=None):
    fn = getattr(leaf, "grad_grad_trace_analytic_vjp_from_cache", None)
    if callable(fn):
        return fn(cache, w, out_dim=out_dim)

    gg = getattr(leaf, "grad_grad_analytic_vjp_from_cache", None)
    if callable(gg):
        return gg(cache, _projected_weight_tensor(cache, w), out_dim=out_dim)

    raise AttributeError(f"{type(leaf).__name__} has no trace-VJP implementation")


def _leaf_trace_Hdiag(leaf, cache, out_dim=None):
    fn = getattr(leaf, "grad_grad_trace_analytic_Hessian_diag_from_cache", None)
    if callable(fn):
        return fn(cache, out_dim=out_dim)

    P = int(getattr(leaf, "num_parameters", lambda: 0)())
    x = cache["x"]
    eye = torch.eye(P, device=x.device, dtype=x.dtype)

    if out_dim is None:
        O = int(cache["O"])
        rows = [_leaf_trace_Hdiag(leaf, cache, out_dim=o).reshape(-1) for o in range(O)]
        return torch.stack(rows, dim=0)

    d = x.new_empty(P)
    for p in range(P):
        col = _as_output_matrix(_leaf_trace_jvp(leaf, cache, eye[p], out_dim=out_dim)).reshape(-1)
        d[p] = (col * col).sum()
    return d.unsqueeze(0)


def _leaf_trace_H(leaf, cache, out_dim=None):
    fn = getattr(leaf, "grad_grad_trace_analytic_Hessian_from_cache", None)
    if callable(fn):
        return fn(cache, out_dim=out_dim)

    P = int(getattr(leaf, "num_parameters", lambda: 0)())
    x = cache["x"]
    eye = torch.eye(P, device=x.device, dtype=x.dtype)

    if out_dim is None:
        O = int(cache["O"])
        rows = [_leaf_trace_H(leaf, cache, out_dim=o).squeeze(0) for o in range(O)]
        return torch.stack(rows, dim=0)

    H = x.new_empty(P, P)
    for p in range(P):
        col = _as_output_matrix(_leaf_trace_jvp(leaf, cache, eye[p], out_dim=out_dim)).reshape(-1)
        H[:, p] = _as_row_matrix(_leaf_trace_vjp(leaf, cache, col, out_dim=out_dim)).reshape(-1)
    H = 0.5 * (H + H.t())
    return H.unsqueeze(0)


def _assign_leaf_rows(dst, row_start, param_slice, leaf_cache, rows, *, out_offset=0):
    rows = _as_row_matrix(rows)
    P_total = int(param_slice.stop - param_slice.start)

    if rows.size(1) == P_total:
        dst[row_start:row_start + rows.size(0), param_slice] = rows
        return

    P_out = int(leaf_cache.get("S", 1) * leaf_cache.get("Pseg", P_total))
    if rows.size(1) != P_out:
        raise RuntimeError(
            f"Leaf row width {rows.size(1)} incompatible with global slice {P_total} and per-output width {P_out}"
        )

    for o in range(rows.size(0)):
        idx = out_offset + o
        s = slice(param_slice.start + idx * P_out, param_slice.start + (idx + 1) * P_out)
        dst[row_start + o, s] = rows[o]


def _assign_leaf_hessians(dst, row_start, param_slice, leaf_cache, H, *, out_offset=0):
    H = _as_hessian_batch(H)
    P_total = int(param_slice.stop - param_slice.start)

    if H.size(-1) == P_total:
        dst[row_start:row_start + H.size(0), param_slice, param_slice] = H
        return

    P_out = int(leaf_cache.get("S", 1) * leaf_cache.get("Pseg", P_total))
    if H.size(-1) != P_out:
        raise RuntimeError(
            f"Leaf Hessian width {H.size(-1)} incompatible with global slice {P_total} and per-output width {P_out}"
        )

    for o in range(H.size(0)):
        idx = out_offset + o
        s = slice(param_slice.start + idx * P_out, param_slice.start + (idx + 1) * P_out)
        dst[row_start + o, s, s] = H[o]


def _output_slice_direction(v, cache, out_dim):
    if v is None or (not torch.is_tensor(v)) or v.ndim != 1:
        return v

    P_out = int(cache.get("S", 1) * cache.get("Pseg", 0))
    O = int(cache.get("O", 1))
    if P_out > 0 and v.numel() == O * P_out:
        o = int(out_dim)
        return v[o * P_out : (o + 1) * P_out]
    return v


def _tag_spla_block(block, **metadata):
    if isinstance(block, dict):
        out = dict(block)
        out["metadata"] = {**dict(block.get("metadata", {}) or {}), **metadata}
        return out
    return block


class IdentityAdaptor(nn.Module, LAProvider):
    def __init__(self): super().__init__()

    def num_parameters(self): return 0

    def forward(self, x): return x

    def _to_2d(self, t):
        if t is None: return None
        return t.unsqueeze(-1) if t.ndim == 1 else t

    def build_cache(self, data, **kw):
        x = data[0]
        y = data[1] if len(data) > 1 else None
        f = self._to_2d(self.forward(x)).detach()
        return dict(x=x, y=y, f=f, SegmentedModel=False, S=1, Pseg=0, O=int(f.shape[-1]))

    def jvp(self, cache, v, out_dim=None):
        B = int(cache["f"].shape[0])
        O = int(cache["f"].shape[-1])
        if out_dim is None:
            z = cache["f"].new_zeros(B, O)
            return z.squeeze(-1) if O == 1 else z
        return cache["f"].new_zeros(B)

    def vjp(self, cache, w, out_dim=None):
        if out_dim is None:
            O = int(cache["f"].shape[-1])
            return cache["f"].new_zeros(O, 0)
        return cache["f"].new_zeros(1, 0)

    def grad(self, cache, out_dim=None):
        x = cache["x"]
        x2 = self._to_2d(x)
        B, Nx = int(x2.shape[0]), int(x2.shape[-1])
        I = torch.eye(Nx, device=x2.device, dtype=x2.dtype).expand(B, Nx, Nx)
        if out_dim is None: return I
        return I[:, out_dim:out_dim+1, :]

    def grad_grad(self, cache, out_dim=None):
        x = cache["x"]
        x2 = self._to_2d(x)
        B, Nx = int(x2.shape[0]), int(x2.shape[-1])
        z = x2.new_zeros(B, Nx, Nx, Nx)
        if out_dim is None: return z
        return z[:, out_dim:out_dim+1, :, :]

    def grad_grad_trace_from_cache(self, cache, out_dim=None):
        f = _as_output_matrix(cache["f"])
        z = f.new_zeros(f.shape[0], f.shape[1])
        return z if out_dim is None else z[:, 0]

    def grad_grad_trace_analytic_jvp_from_cache(self, cache, v, out_dim=None):
        return self.grad_grad_trace_from_cache(cache, out_dim=out_dim)

    def grad_grad_trace_analytic_vjp_from_cache(self, cache, w, out_dim=None):
        f = _as_output_matrix(cache["f"])
        P = int(cache.get("S", 1) * cache.get("Pseg", 0))
        if out_dim is None:
            return f.new_zeros(int(cache["O"]), P)
        return f.new_zeros(1, P)

    def grad_grad_trace_analytic_Hessian_diag_from_cache(self, cache, out_dim=None):
        f = _as_output_matrix(cache["f"])
        P = int(cache.get("S", 1) * cache.get("Pseg", 0))
        if out_dim is None:
            return f.new_zeros(int(cache["O"]), P)
        return f.new_zeros(1, P)

    def grad_grad_trace_analytic_Hessian_from_cache(self, cache, out_dim=None):
        f = _as_output_matrix(cache["f"])
        P = int(cache.get("S", 1) * cache.get("Pseg", 0))
        if out_dim is None:
            return f.new_zeros(int(cache["O"]), P, P)
        return f.new_zeros(1, P, P)

    def blocks(self, *a, **k):
        if False: yield None

class ConcatAdaptor(nn.Module, LAProvider):
    def __init__(self, leaves, param_leaf=None, dim=-1):
        super().__init__()
        self.leaf = torch.nn.ModuleList(list(leaves))
        self.dim = dim

        if param_leaf is None:
            nz = [i for i,lf in enumerate(self.leaf)
                  if int(getattr(lf,"num_parameters",lambda:0)()) != 0]
            if len(nz) == 0: param_leaf = 0
            elif len(nz) == 1: param_leaf = nz[0]
            else: raise ValueError(f"ConcatAdaptor: expected <=1 parameterised leaf, got {nz}")
        self.param_leaf = int(param_leaf)

        if not (0 <= self.param_leaf < len(self.leaf)):
            raise IndexError(f"param_leaf={self.param_leaf} out of range for {len(self.leaf)} leaves")
        self._main = self.leaf[self.param_leaf]

        bad=[]
        for i,lf in enumerate(self.leaf):
            if i == self.param_leaf: continue
            np = int(getattr(lf,"num_parameters",lambda:0)())
            if np != 0: bad.append((i, type(lf).__name__, np))
        if bad:
            raise ValueError(f"aux leaves must be parameter-free; got {bad}")

    @property
    def base_model(self):
        return getattr(self._main, "base_model", None)

    def num_parameters(self):
        return int(getattr(self._main, "num_parameters", lambda: 0)())

    def _to_2d(self, t):
        if t is None: return None
        return t.unsqueeze(-1) if t.ndim == 1 else t

    def forward(self, x):
        outs = [self._to_2d(lf(x)) for lf in self.leaf]
        return torch.cat(outs, dim=self.dim)

    def build_cache(self, data, **kw):
        x = data[0]
        y = data[1] if len(data) > 1 else None
        leaf_caches, fs, O_parts = [], [], []
        for lf in self.leaf:
            c = lf.build_cache(data, **kw) if hasattr(lf, "build_cache") else dict(x=x, y=y, f=self._to_2d(lf(x)).detach())
            f = self._to_2d(c.get("f", lf(x))).detach()
            leaf_caches.append(c); fs.append(f); O_parts.append(int(f.shape[-1]))
        f_cat = torch.cat(fs, dim=self.dim)
        main_cache = leaf_caches[self.param_leaf]
        param_out_start = int(sum(O_parts[:self.param_leaf]))
        O_main = int(fs[self.param_leaf].shape[-1])
        return dict(
            x=x, y=y, f=f_cat.detach(),
            leaves=leaf_caches,
            O_parts=O_parts,
            O_main=O_main,
            O=int(f_cat.shape[-1]),
            param_out_start=param_out_start,
            SegmentedModel=bool(main_cache.get("SegmentedModel", False)),
            S=int(main_cache.get("S", 1)),
            Pseg=int(main_cache.get("Pseg", self.num_parameters() if self.num_parameters() else 0)),
        )

    def _prange(self, cache):
        s=int(cache.get("param_out_start",0)); e=s+int(cache["O_main"]); return s,e

    def _orange(self, cache, leaf_idx):
        start = int(sum(cache["O_parts"][:leaf_idx]))
        stop = start + int(cache["O_parts"][leaf_idx])
        return start, stop

    def _trace_leaf_cache(self, cache, leaf_idx):
        start, stop = self._orange(cache, leaf_idx)
        return _leaf_trace_cache(cache, cache["leaves"][leaf_idx], start=start, size=stop-start)

    def jvp(self, cache, v, out_dim=None):
        f=cache["f"]; B=int(f.shape[0])
        c0=cache["leaves"][self.param_leaf]
        start,end=self._prange(cache)
        if out_dim is None:
            j0=self._to_2d(self._main.jvp(c0, v, out_dim=None))
            parts=[]
            for i,o in enumerate(cache["O_parts"]):
                parts.append(j0 if i==self.param_leaf else f.new_zeros(B,int(o)))
            return torch.cat(parts, dim=-1)
        od=int(out_dim)
        if start <= od < end:
            return self._main.jvp(c0, v, out_dim=od-start)
        return f.new_zeros(B)

    def vjp(self, cache, w, out_dim=None):
        f=cache["f"]; c0=cache["leaves"][self.param_leaf]
        start,end=self._prange(cache)
        S=int(cache["S"]); Pseg=int(cache["Pseg"]); P=int(S*Pseg)
        if w is None:
            if out_dim is None:
                Z = f.new_zeros(int(cache["O"]), P)
                Z[start:end] = self._main.vjp(c0, None, out_dim=None)
                return Z
            return f.new_zeros(1, P)
        if out_dim is None:
            w2=self._to_2d(w)
            return self._main.vjp(c0, w2[:, start:end], out_dim=None)
        od=int(out_dim)
        if start <= od < end:
            wcol = w if w.ndim==1 else w[:, od]
            return self._main.vjp(c0, wcol, out_dim=od-start)
        return f.new_zeros(1, P)

    def jacobian(self, cache, out_dim=None):
        c0 = cache["leaves"][self.param_leaf]
        start = int(cache.get("param_out_start", 0))
        O_main = int(cache["O_main"])

        if out_dim is None:
            return self._main.jacobian(c0, out_dim=None)  # (B, O_main, Pslice)

        od = int(out_dim)
        if start <= od < start + O_main:
            return self._main.jacobian(c0, out_dim=od - start)

        # output slice has no parameters → zero Jacobian slice (B,1,Pslice)
        Jref = self._main.jacobian(c0, out_dim=0)
        return Jref.new_zeros(Jref.shape[0], 1, Jref.shape[-1])

    def grad(self, cache, out_dim=None):
        x=cache["x"]; x2=self._to_2d(x)
        parts=[]
        for i,lf in enumerate(self.leaf):
            ci=cache["leaves"][i]
            if i==self.param_leaf:
                gi=self._main.grad(ci, out_dim=None)
            else:
                if hasattr(lf,"grad"):
                    gi=lf.grad(ci, out_dim=None)
                else:
                    fi=self._to_2d(ci.get("f", lf(x2)))
                    B,Nx=int(x2.shape[0]),int(x2.shape[-1])
                    gi=torch.eye(Nx,device=x2.device,dtype=x2.dtype).expand(B,Nx,Nx) if fi.shape==x2.shape else x2.new_zeros(B,int(fi.shape[-1]),Nx)
            parts.append(gi)
        G=torch.cat(parts, dim=1)
        if out_dim is None: return G
        od=int(out_dim); return G[:, od:od+1, :]

    def grad_grad(self, cache, out_dim=None):
        x=cache["x"]; x2=self._to_2d(x)
        parts=[]
        for i,lf in enumerate(self.leaf):
            ci=cache["leaves"][i]
            if i==self.param_leaf:
                ggi=self._main.grad_grad(ci, out_dim=None) if hasattr(self._main,"grad_grad") else x2.new_zeros(x2.shape[0], int(cache["O_main"]), x2.shape[-1], x2.shape[-1])
            else:
                if hasattr(lf,"grad_grad"):
                    ggi=lf.grad_grad(ci, out_dim=None)
                else:
                    fi=self._to_2d(ci.get("f", lf(x2)))
                    B,Nx=int(x2.shape[0]),int(x2.shape[-1])
                    ggi=x2.new_zeros(B,int(fi.shape[-1]),Nx,Nx)
            parts.append(ggi)
        GG=torch.cat(parts, dim=1)
        if out_dim is None: return GG
        od=int(out_dim); return GG[:, od:od+1, :, :]

    def grad_grad_trace_from_cache(self, cache, out_dim=None):
        if out_dim is None:
            parts = []
            for i, leaf in enumerate(self.leaf):
                ci = self._trace_leaf_cache(cache, i)
                parts.append(_leaf_trace_value(leaf, ci))
            return torch.cat(parts, dim=1)

        od = int(out_dim)
        off = 0
        for i, leaf in enumerate(self.leaf):
            Oj = int(cache["O_parts"][i])
            if off <= od < off + Oj:
                ci = self._trace_leaf_cache(cache, i)
                return _leaf_trace_value(leaf, ci)[:, od - off]
            off += Oj
        raise IndexError(f"out_dim={out_dim} out of range for O={cache['O']}")

    def grad_grad_trace_analytic_jvp_from_cache(self, cache, v, out_dim=None):
        f = _as_output_matrix(cache["f"])
        B = int(f.shape[0])
        start, end = self._prange(cache)
        ci = self._trace_leaf_cache(cache, self.param_leaf)

        if out_dim is None:
            j0 = _as_output_matrix(_leaf_trace_jvp(self._main, ci, v, out_dim=None))
            parts = []
            for i, o in enumerate(cache["O_parts"]):
                parts.append(j0 if i == self.param_leaf else f.new_zeros(B, int(o)))
            return torch.cat(parts, dim=1)

        od = int(out_dim)
        if start <= od < end:
            v_local = _output_slice_direction(v, ci, od - start)
            return _leaf_trace_jvp(self._main, ci, v_local, out_dim=od - start)
        return f.new_zeros(B)

    def grad_grad_trace_analytic_vjp_from_cache(self, cache, w, out_dim=None):
        f = _as_output_matrix(cache["f"])
        start, end = self._prange(cache)
        P = int(cache["S"] * cache["Pseg"])
        ci = self._trace_leaf_cache(cache, self.param_leaf)

        if out_dim is None:
            w2 = _as_output_matrix(w)
            g0 = _as_row_matrix(_leaf_trace_vjp(self._main, ci, w2[:, start:end], out_dim=None))
            G = f.new_zeros(int(cache["O"]), P)
            G[start:end] = g0
            return G

        od = int(out_dim)
        if start <= od < end:
            wcol = w if w.ndim == 1 else w[:, od]
            return _as_row_matrix(_leaf_trace_vjp(self._main, ci, wcol, out_dim=od - start))
        return f.new_zeros(1, P)

    def grad_grad_trace_analytic_Hessian_diag_from_cache(self, cache, out_dim=None):
        f = _as_output_matrix(cache["f"])
        start, end = self._prange(cache)
        P = int(cache["S"] * cache["Pseg"])
        ci = self._trace_leaf_cache(cache, self.param_leaf)

        if out_dim is None:
            d0 = _as_row_matrix(_leaf_trace_Hdiag(self._main, ci, out_dim=None))
            D = f.new_zeros(int(cache["O"]), P)
            D[start:end] = d0
            return D

        od = int(out_dim)
        if start <= od < end:
            return _as_row_matrix(_leaf_trace_Hdiag(self._main, ci, out_dim=od - start))
        return f.new_zeros(1, P)

    def grad_grad_trace_analytic_Hessian_from_cache(self, cache, out_dim=None):
        f = _as_output_matrix(cache["f"])
        start, end = self._prange(cache)
        P = int(cache["S"] * cache["Pseg"])
        ci = self._trace_leaf_cache(cache, self.param_leaf)

        if out_dim is None:
            H0 = _as_hessian_batch(_leaf_trace_H(self._main, ci, out_dim=None))
            H = f.new_zeros(int(cache["O"]), P, P)
            H[start:end] = H0
            return H

        od = int(out_dim)
        if start <= od < end:
            return _as_hessian_batch(_leaf_trace_H(self._main, ci, out_dim=od - start))
        return f.new_zeros(1, P, P)

    @torch.no_grad()
    def spla_parameter_blocks(self, cache=None, solved_context=None):
        hook = getattr(self._main, "spla_parameter_blocks", None)
        if not callable(hook) or not isinstance(cache, dict) or "leaves" not in cache:
            return []
        ctx = dict(solved_context or {})
        provider_offset = int(ctx.get("provider_offset", 0) or 0)
        child_ctx = {
            **ctx,
            "provider_offset": provider_offset,
            "stage_key": (ctx.get("stage_key", ("concat", id(self))), "leaf", int(self.param_leaf)),
            "block_key_prefix": ("concat_leaf", provider_offset, int(self.param_leaf)),
        }
        leaf_cache = self._trace_leaf_cache(cache, self.param_leaf)
        blocks = hook(leaf_cache, child_ctx) or []
        return [
            _tag_spla_block(
                block,
                wrapper="ConcatAdaptor",
                wrapper_provider_id=id(self),
                param_leaf=int(self.param_leaf),
                output_offset=int(cache.get("param_out_start", 0) or 0),
            )
            for block in blocks
        ]

    @torch.no_grad()
    def spla_solver_blocks(self, cache=None, solved_context=None):
        return self.spla_parameter_blocks(cache, solved_context)

    @torch.no_grad()
    def spla_atomic_hinges(self, cache, solved_context=None):
        hook = getattr(self._main, "spla_atomic_hinges", None)
        if not callable(hook) or not isinstance(cache, dict) or "leaves" not in cache:
            return [], {}
        ctx = dict(solved_context or {})
        provider_offset = int(ctx.get("provider_offset", 0) or 0)
        child_ctx = {
            **ctx,
            "provider_offset": provider_offset,
            "stage_key": (ctx.get("stage_key", ("concat", id(self))), "leaf", int(self.param_leaf)),
            "block_key_prefix": ("concat_leaf", provider_offset, int(self.param_leaf)),
        }
        leaf_cache = self._trace_leaf_cache(cache, self.param_leaf)
        descs, geoms = hook(leaf_cache, child_ctx)
        output_offset = int(cache.get("param_out_start", 0) or 0)
        tagged = []
        for desc in descs or []:
            tagged.append(
                replace(
                    desc,
                    metadata={
                        **dict(desc.metadata),
                        "wrapper": "ConcatAdaptor",
                        "wrapper_provider_id": id(self),
                        "param_leaf": int(self.param_leaf),
                        "output_offset": output_offset,
                    },
                )
            )
        return tagged, dict(geoms or {})

    def _spla_slice_row_weight(self, cache, row_weight, start: int, stop: int):
        if row_weight is None or not isinstance(cache, dict) or "x" not in cache:
            return row_weight
        B = int(cache["x"].shape[0])
        O = int(cache.get("O", 1) or 1)
        w = torch.as_tensor(row_weight, device=cache["x"].device)
        if w.ndim == 0:
            return w
        if w.ndim == 1:
            if int(w.numel()) == B:
                return w
            if int(w.numel()) == B * O:
                return w.reshape(B, O)[:, int(start):int(stop)]
            return w
        wr = w.reshape(B, -1)
        if int(wr.shape[1]) == O:
            return wr[:, int(start):int(stop)]
        return row_weight

    @torch.no_grad()
    def spla_selected_normal(
        self,
        cache,
        selected,
        *,
        out_dim=None,
        row_weight=None,
        row_weight_scalar=None,
        normalize: bool = False,
    ):
        hook = getattr(self._main, "spla_selected_normal", None)
        if not callable(hook):
            hook = getattr(self._main, "selected_normal", None)
        if not callable(hook) or not isinstance(cache, dict) or "leaves" not in cache:
            return None
        start, stop = self._prange(cache)
        leaf_cache = self._trace_leaf_cache(cache, self.param_leaf)
        rw = self._spla_slice_row_weight(cache, row_weight, start, stop)
        od = None if out_dim is None else int(out_dim) - int(start)
        if od is not None and (od < 0 or od >= stop - start):
            return None
        return hook(
            leaf_cache,
            selected,
            out_dim=od,
            row_weight=rw,
            row_weight_scalar=row_weight_scalar,
            normalize=normalize,
        )

    def spla_cache_semantics(self, cache=None):
        leaf_cache = self._trace_leaf_cache(cache, self.param_leaf) if isinstance(cache, dict) and "leaves" in cache else None
        hook = getattr(self._main, "spla_cache_semantics", None)
        base_sem = dict(hook(leaf_cache) if callable(hook) else {})
        hooks = dict(base_sem.get("hooks", {}) or {})
        hooks.update(
            {
                "spla_atomic_hinges": callable(getattr(self, "spla_atomic_hinges", None)),
                "spla_solver_blocks": callable(getattr(self, "spla_solver_blocks", None)),
                "spla_selected_normal": callable(getattr(self, "spla_selected_normal", None)),
            }
        )
        return {
            **base_sem,
            "provider": type(self).__name__,
            "param_leaf": int(self.param_leaf),
            "index_space": "concat_parameter_leaf_local",
            "hooks": hooks,
        }

    def blocks(self, *a, **k):
        yield from self._main.blocks(*a, **k)

class CatAdaptor(nn.Module, LAProvider):
    def __init__(self, leaves):
        super().__init__()
        if not leaves:
            raise ValueError("CatAdaptor: need at least one leaf")
        self.leaf = nn.ModuleList(leaves)

        off = 0; self._slice = []
        for m in self.leaf:
            n = m.num_parameters()
            self._slice.append(slice(off, off+n))
            off += n
        self._total_params = off

        self._O_parts = []
        for l in self.leaf:
            if hasattr(l, "O"):
                self._O_parts.append(int(l.O))
            else:
                base = getattr(l, "base_model", getattr(l, "model", None))
                self._O_parts.append(int(getattr(base, "Nout_size", 1)))
        self.O = sum(self._O_parts)

        self._device = next(self.leaf[0].parameters()).device

    def num_parameters(self):
        return self._total_params

    def named_parameters(self,*a,**k):
        for i,leaf in enumerate(self.leaf):
            for n,p in leaf.named_parameters(*a,**k):
                yield f"leaf{i}.{n}", p

    def _split_dir(self, v):
        if v is None: return [None]*len(self.leaf)
        return [v[s] for s in self._slice]

    def forward(self, x):
        outs = []
        for leaf in self.leaf:
            z = leaf(x)
            if z.ndim == 1: z = z.unsqueeze(1)
            outs.append(z)
        return torch.cat(outs, dim=-1)

    def residuals(self, cache, data=None, *, track_grad=False):
        x, y, *_ = (cache['x'], cache['y']) if data is None else data
        with torch.set_grad_enabled(track_grad):
            r = y - self.forward(x)
        return r if track_grad else r.detach()

    def residuals_lm(self, _p, model_fn, data, *, track_grad=False):
        x, y, *_ = data
        with torch.set_grad_enabled(track_grad):
            r = y - model_fn(x)
        return r if track_grad else r.detach()

    def build_cache(self, data, **kw):
        x, y, *_ = data
        leaf_caches = [leaf.build_cache(data, **kw) for leaf in self.leaf]
        return dict(
            leaves        = leaf_caches,
            x             = x,
            y             = y,
            SegmentedModel= False,
            S             = 1,
            Pseg          = self.num_parameters(),
            O             = self.O,
            f             = self.forward(x).detach(),
        )

    def _orange(self, leaf_idx):
        start = int(sum(self._O_parts[:leaf_idx]))
        stop = start + int(self._O_parts[leaf_idx])
        return start, stop

    def _trace_leaf_cache(self, cache, leaf_idx):
        start, stop = self._orange(leaf_idx)
        return _leaf_trace_cache(cache, cache["leaves"][leaf_idx], start=start, size=stop-start)

    def jvp(self, cache, v, out_dim=None):
        vs      = self._split_dir(v)
        caches  = cache['leaves']
        outs    = []
        for li, leaf in enumerate(self.leaf):
            jv_leaf = leaf.jvp(caches[li], vs[li], out_dim=None)
            if jv_leaf.ndim == 1: jv_leaf = jv_leaf.unsqueeze(1)
            outs.append(jv_leaf)
        Jv = torch.cat(outs, dim=1)
        if out_dim is not None:
            return Jv[:, out_dim]
        return Jv.squeeze(-1) if Jv.shape[-1] == 1 else Jv

    def vjp(self, cache, v, out_dim=None):
        if v is None:
            return torch.zeros(self.O, self.num_parameters(),
                               dtype=cache['leaves'][0]['f'].dtype,
                               device=self._device)
        if v.ndim == 1:
            v = v.unsqueeze(1)
        leaf_caches = cache['leaves']
        outs = []
        offO = 0
        for li, leaf in enumerate(self.leaf):
            Oj = self._O_parts[li]
            v_leaf = v[:, offO:offO+Oj]
            outs.append(leaf.vjp(leaf_caches[li], v_leaf, out_dim=None))
            offO += Oj
        return torch.cat(outs, dim=-1)

    def jacobian(self, cache):
        leaf_caches = cache['leaves']
        B = leaf_caches[0]['f'].size(0)
        P = self._total_params
        J_parts = []
        for li, leaf in enumerate(self.leaf):
            J_loc = leaf.jacobian(leaf_caches[li])
            if J_loc.ndim == 2:
                J_loc = J_loc.unsqueeze(1)
            B_loc, O_loc, P_loc = J_loc.shape
            assert B_loc == B
            Jg = J_loc.new_zeros(B_loc, O_loc, P)
            s = self._slice[li]
            Jg[..., s] = J_loc
            J_parts.append(Jg)
        return torch.cat(J_parts, dim=1)

    def diag(self, cache, out_dim=None):
        if out_dim is not None:
            raise NotImplementedError("CatAdaptor.diag: out_dim not supported")
        P   = self._total_params
        dev = self._device
        d = torch.zeros(P, device=dev)
        for li, leaf in enumerate(self.leaf):
            d_loc = leaf.diag(cache['leaves'][li], out_dim=None)
            s = self._slice[li]
            d[s] = d_loc
        return d

    def dense(self, cache, out_dim=None):
        if out_dim is not None:
            raise NotImplementedError("CatAdaptor.dense: out_dim not supported")
        P   = self._total_params
        dev = self._device
        D = torch.zeros(P, P, device=dev)
        for li, leaf in enumerate(self.leaf):
            D_loc = leaf.dense(cache['leaves'][li], out_dim=None)
            s = self._slice[li]
            D[s, s] = D_loc
        return D

    def grad_grad_trace_from_cache(self, cache, out_dim=None):
        if out_dim is None:
            parts = []
            for li, leaf in enumerate(self.leaf):
                ci = self._trace_leaf_cache(cache, li)
                parts.append(_leaf_trace_value(leaf, ci))
            out = torch.cat(parts, dim=1)
            return out.squeeze(-1) if out.shape[-1] == 1 else out

        od = int(out_dim)
        off = 0
        for li, leaf in enumerate(self.leaf):
            Oj = int(self._O_parts[li])
            if off <= od < off + Oj:
                ci = self._trace_leaf_cache(cache, li)
                return _leaf_trace_value(leaf, ci)[:, od - off]
            off += Oj
        raise IndexError(f"out_dim={out_dim} out of range for O={self.O}")

    def grad_grad_trace_analytic_jvp_from_cache(self, cache, v, out_dim=None):
        vs = self._split_dir(v)

        if out_dim is None:
            outs = []
            for li, leaf in enumerate(self.leaf):
                ci = self._trace_leaf_cache(cache, li)
                outs.append(_as_output_matrix(_leaf_trace_jvp(leaf, ci, vs[li], out_dim=None)))
            Jv = torch.cat(outs, dim=1)
            return Jv.squeeze(-1) if Jv.shape[-1] == 1 else Jv

        od = int(out_dim)
        off = 0
        for li, leaf in enumerate(self.leaf):
            Oj = int(self._O_parts[li])
            if off <= od < off + Oj:
                ci = self._trace_leaf_cache(cache, li)
                v_local = _output_slice_direction(vs[li], ci, od - off)
                return _leaf_trace_jvp(leaf, ci, v_local, out_dim=od - off)
            off += Oj
        raise IndexError(f"out_dim={out_dim} out of range for O={self.O}")

    def grad_grad_trace_analytic_vjp_from_cache(self, cache, w, out_dim=None):
        P = self._total_params
        dev = cache["x"].device
        dtype = cache["x"].dtype

        if out_dim is None:
            w2 = _as_output_matrix(w)
            G = torch.zeros(self.O, P, device=dev, dtype=dtype)
            offO = 0
            for li, leaf in enumerate(self.leaf):
                Oj = int(self._O_parts[li])
                ci = self._trace_leaf_cache(cache, li)
                g_loc = _as_row_matrix(_leaf_trace_vjp(leaf, ci, w2[:, offO:offO + Oj], out_dim=None))
                _assign_leaf_rows(G, offO, self._slice[li], ci, g_loc)
                offO += Oj
            return G

        od = int(out_dim)
        offO = 0
        for li, leaf in enumerate(self.leaf):
            Oj = int(self._O_parts[li])
            if offO <= od < offO + Oj:
                ci = self._trace_leaf_cache(cache, li)
                w_col = w if w.ndim == 1 else w[:, od]
                g_loc = _as_row_matrix(_leaf_trace_vjp(leaf, ci, w_col, out_dim=od - offO))
                G = torch.zeros(1, P, device=dev, dtype=dtype)
                _assign_leaf_rows(G, 0, self._slice[li], ci, g_loc, out_offset=od - offO)
                return G
            offO += Oj
        raise IndexError(f"out_dim={out_dim} out of range for O={self.O}")

    def grad_grad_trace_analytic_Hessian_diag_from_cache(self, cache, out_dim=None):
        P = self._total_params
        dev = cache["x"].device
        dtype = cache["x"].dtype

        if out_dim is None:
            D = torch.zeros(self.O, P, device=dev, dtype=dtype)
            offO = 0
            for li, leaf in enumerate(self.leaf):
                Oj = int(self._O_parts[li])
                ci = self._trace_leaf_cache(cache, li)
                d_loc = _as_row_matrix(_leaf_trace_Hdiag(leaf, ci, out_dim=None))
                _assign_leaf_rows(D, offO, self._slice[li], ci, d_loc)
                offO += Oj
            return D

        od = int(out_dim)
        offO = 0
        for li, leaf in enumerate(self.leaf):
            Oj = int(self._O_parts[li])
            if offO <= od < offO + Oj:
                ci = self._trace_leaf_cache(cache, li)
                d_loc = _as_row_matrix(_leaf_trace_Hdiag(leaf, ci, out_dim=od - offO))
                D = torch.zeros(1, P, device=dev, dtype=dtype)
                _assign_leaf_rows(D, 0, self._slice[li], ci, d_loc, out_offset=od - offO)
                return D
            offO += Oj
        raise IndexError(f"out_dim={out_dim} out of range for O={self.O}")

    def grad_grad_trace_analytic_Hessian_from_cache(self, cache, out_dim=None):
        P = self._total_params
        dev = cache["x"].device
        dtype = cache["x"].dtype

        if out_dim is None:
            H = torch.zeros(self.O, P, P, device=dev, dtype=dtype)
            offO = 0
            for li, leaf in enumerate(self.leaf):
                Oj = int(self._O_parts[li])
                ci = self._trace_leaf_cache(cache, li)
                H_loc = _as_hessian_batch(_leaf_trace_H(leaf, ci, out_dim=None))
                s = self._slice[li]
                _assign_leaf_hessians(H, offO, s, ci, H_loc)
                offO += Oj
            return H

        od = int(out_dim)
        offO = 0
        for li, leaf in enumerate(self.leaf):
            Oj = int(self._O_parts[li])
            if offO <= od < offO + Oj:
                ci = self._trace_leaf_cache(cache, li)
                H_loc = _as_hessian_batch(_leaf_trace_H(leaf, ci, out_dim=od - offO))
                H = torch.zeros(1, P, P, device=dev, dtype=dtype)
                s = self._slice[li]
                _assign_leaf_hessians(H, 0, s, ci, H_loc, out_offset=od - offO)
                return H
            offO += Oj
        raise IndexError(f"out_dim={out_dim} out of range for O={self.O}")

    def pre_block_hook(self, p_vec, *, a_idx=None, b_idx=None, c_idx=None, K_idx=None):
        offset = 0
        for leaf in self.leaf:
            P_leaf = leaf.num_parameters()
            if P_leaf == 0:
                continue
            p_leaf = p_vec[offset:offset+P_leaf]
            def _subset(idxs):
                if idxs is None: return None
                mask = (idxs >= offset) & (idxs < offset + P_leaf)
                if not mask.any(): return None
                return idxs[mask] - offset
            a_sub, b_sub, c_sub, K_sub = map(_subset, (a_idx, b_idx, c_idx, K_idx))
            if any(x is not None for x in (a_sub, b_sub, c_sub, K_sub)):
                leaf.pre_block_hook(p_leaf,
                                    a_idx=a_sub,
                                    b_idx=b_sub,
                                    c_idx=c_sub,
                                    K_idx=K_sub)
            offset += P_leaf

    @torch.no_grad()
    def spla_parameter_blocks(self, cache=None, solved_context=None):
        if not isinstance(cache, dict) or "leaves" not in cache:
            return []
        ctx = dict(solved_context or {})
        provider_offset = int(ctx.get("provider_offset", 0) or 0)
        total_parameters = int(ctx.get("total_parameters", self._total_params) or self._total_params)
        solve_n = int(ctx.get("solve_n", total_parameters) or total_parameters)
        blocks = []
        for li, leaf in enumerate(self.leaf):
            hook = getattr(leaf, "spla_parameter_blocks", None)
            if not callable(hook):
                continue
            child_offset = provider_offset + int(self._slice[li].start)
            child_ctx = {
                **ctx,
                "provider_offset": child_offset,
                "total_parameters": total_parameters,
                "solve_n": solve_n,
                "stage_key": (ctx.get("stage_key", ("cat", id(self))), "leaf", int(li)),
                "block_key_prefix": ("cat_leaf", child_offset, int(li)),
            }
            leaf_cache = self._trace_leaf_cache(cache, li)
            for block in hook(leaf_cache, child_ctx) or []:
                blocks.append(
                    _tag_spla_block(
                        block,
                        wrapper="CatAdaptor",
                        wrapper_provider_id=id(self),
                        leaf=int(li),
                        leaf_parameter_offset=int(self._slice[li].start),
                    )
                )
        return blocks

    @torch.no_grad()
    def spla_solver_blocks(self, cache=None, solved_context=None):
        return self.spla_parameter_blocks(cache, solved_context)

    @torch.no_grad()
    def spla_atomic_hinges(self, cache, solved_context=None):
        if not isinstance(cache, dict) or "leaves" not in cache:
            return [], {}
        ctx = dict(solved_context or {})
        provider_offset = int(ctx.get("provider_offset", 0) or 0)
        total_parameters = int(ctx.get("total_parameters", self._total_params) or self._total_params)
        solve_n = int(ctx.get("solve_n", total_parameters) or total_parameters)
        descriptors = []
        geometries = {}
        for li, leaf in enumerate(self.leaf):
            hook = getattr(leaf, "spla_atomic_hinges", None)
            if not callable(hook):
                continue
            child_offset = provider_offset + int(self._slice[li].start)
            child_ctx = {
                **ctx,
                "provider_offset": child_offset,
                "total_parameters": total_parameters,
                "solve_n": solve_n,
                "stage_key": (ctx.get("stage_key", ("cat", id(self))), "leaf", int(li)),
                "block_key_prefix": ("cat_leaf", child_offset, int(li)),
            }
            leaf_cache = self._trace_leaf_cache(cache, li)
            descs, geoms = hook(leaf_cache, child_ctx)
            for desc in descs or []:
                descriptors.append(
                    replace(
                        desc,
                        metadata={
                            **dict(desc.metadata),
                            "wrapper": "CatAdaptor",
                            "wrapper_provider_id": id(self),
                            "leaf": int(li),
                            "leaf_parameter_offset": int(self._slice[li].start),
                        },
                    )
                )
            geometries.update(geoms or {})
        return descriptors, geometries

    def _spla_slice_row_weight(self, cache, row_weight, start: int, stop: int):
        if row_weight is None or not isinstance(cache, dict) or "x" not in cache:
            return row_weight
        B = int(cache["x"].shape[0])
        O = int(cache.get("O", 1) or 1)
        w = torch.as_tensor(row_weight, device=cache["x"].device)
        if w.ndim == 0:
            return w
        if w.ndim == 1:
            if int(w.numel()) == B:
                return w
            if int(w.numel()) == B * O:
                return w.reshape(B, O)[:, int(start):int(stop)]
            return w
        wr = w.reshape(B, -1)
        if int(wr.shape[1]) == O:
            return wr[:, int(start):int(stop)]
        return row_weight

    @torch.no_grad()
    def spla_selected_normal(
        self,
        cache,
        selected,
        *,
        out_dim=None,
        row_weight=None,
        row_weight_scalar=None,
        normalize: bool = False,
    ):
        if not isinstance(cache, dict) or "leaves" not in cache:
            return None
        idx = torch.as_tensor(selected, dtype=torch.long).reshape(-1)
        h = int(idx.numel())
        if h <= 0:
            return torch.zeros(0, 0)
        H = None
        out_start = 0
        for li, leaf in enumerate(self.leaf):
            hook = getattr(leaf, "spla_selected_normal", None)
            if not callable(hook):
                hook = getattr(leaf, "selected_normal", None)
            if not callable(hook):
                return None
            p_start = int(self._slice[li].start)
            p_stop = int(self._slice[li].stop)
            mask = (idx >= p_start) & (idx < p_stop)
            O_leaf = int(self._O_parts[li]) if li < len(self._O_parts) else 1
            out_stop = out_start + O_leaf
            if bool(mask.any().item()):
                pos = torch.nonzero(mask, as_tuple=False).flatten()
                leaf_idx = idx.index_select(0, pos) - p_start
                leaf_cache = self._trace_leaf_cache(cache, li)
                rw = self._spla_slice_row_weight(cache, row_weight, out_start, out_stop)
                od = None if out_dim is None else int(out_dim) - int(out_start)
                if od is not None and (od < 0 or od >= O_leaf):
                    out_start = out_stop
                    continue
                block = hook(
                    leaf_cache,
                    leaf_idx,
                    out_dim=od,
                    row_weight=rw,
                    row_weight_scalar=row_weight_scalar,
                    normalize=normalize,
                )
                if block is None:
                    return None
                block = torch.as_tensor(block)
                if H is None:
                    H = block.new_zeros(h, h)
                pos_d = pos.to(device=H.device, dtype=torch.long)
                H.index_put_((pos_d[:, None], pos_d[None, :]), block, accumulate=True)
            out_start = out_stop
        return H if H is not None else torch.zeros(h, h)

    def spla_cache_semantics(self, cache=None):
        child = []
        for li, leaf in enumerate(self.leaf):
            hook = getattr(leaf, "spla_cache_semantics", None)
            leaf_cache = self._trace_leaf_cache(cache, li) if isinstance(cache, dict) and "leaves" in cache else None
            child.append(dict(hook(leaf_cache) if callable(hook) else {"provider": type(leaf).__name__}))
        return {
            "provider": type(self).__name__,
            "index_space": "cat_leaf_parameter_offsets",
            "leaf_count": int(len(self.leaf)),
            "children": tuple(child),
            "hooks": {
                "spla_atomic_hinges": callable(getattr(self, "spla_atomic_hinges", None)),
                "spla_solver_blocks": callable(getattr(self, "spla_solver_blocks", None)),
                "spla_selected_normal": callable(getattr(self, "spla_selected_normal", None)),
            },
        }

    def blocks(self, *_, shuffle: bool = False, **__):
        P   = self._total_params
        dev = self._device
        ana_parts, glob_parts = [], []
        cursor = 0
        for leaf in self.leaf:
            for blk_leaf in leaf.blocks():
                ana = blk_leaf.get('analytic_map', None)
                gmp = blk_leaf.get('global_map',   None)
                if isinstance(ana, slice):
                    ana = torch.arange(ana.start, ana.stop, device=dev, dtype=torch.long)
                elif isinstance(ana, torch.Tensor):
                    ana = ana.to(device=dev, dtype=torch.long)
                else:
                    raise RuntimeError("CatAdaptor.blocks: leaf block missing analytic_map")
                if isinstance(gmp, slice):
                    gmp = torch.arange(gmp.start, gmp.stop, device=dev, dtype=torch.long)
                elif isinstance(gmp, torch.Tensor):
                    gmp = gmp.to(device=dev, dtype=torch.long)
                else:
                    raise RuntimeError("CatAdaptor.blocks: leaf block missing global_map")
                ana_parts.append(ana + cursor)
                glob_parts.append(gmp + cursor)
                cursor += int(ana.numel())
        if cursor != P:
            raise RuntimeError(f"CatAdaptor.blocks: size mismatch; built {cursor} params, expected {P}.")
        analytic_map  = torch.cat(ana_parts).contiguous()
        global_map    = torch.cat(glob_parts).contiguous()
        dimension_map = torch.zeros_like(analytic_map)
        param_idx     = torch.arange(P, device=dev, dtype=torch.long)
        yield dict(
            owner          = id(self),
            segments       = None,
            global_map     = global_map,
            analytic_map   = analytic_map,
            dimension_map  = dimension_map,
            param_idx      = param_idx,
            a_fit_indices  = None,
            b_fit_indices  = None,
            c_fit_indices  = None,
            K_fit_indices  = None,
            weight         = 1.0,
        )

    def linear_refinement(self, residual_modules, device, lam_LM, ridge_val=1e-5):
        return None, None
