# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass

import torch

from nestynet.adaptors.adaptor_utils import _TraceKernelView
from nestynet.adaptors.adaptors import AutogradAdaptor, SegmentedAdaptor

# NOTE: The LM optimizer consumes residual-semantics operators.
# For a forward map f(x,theta) and residual r=y-f:
# *	jvp = -J_f v = J_r v
# *	vjp = -J_f^T w = J_r^T w
# *	Dense/diag built from J^T J are sign-invariant.
# *	Downstream adaptors apply exactly one leading "-" when they use
#      forward-semantics helpers (e.g., analytic_* on the base model)
#      to produce residual-semantics linear ops.
# *	PDE terms that are not of the form y-f
#       (e.g., differential operators L[p]) are already residuals;
#       we don’t add a global "-" to those.


class PDESegmentedAdaptor(SegmentedAdaptor):
    def __init__(self, kernel, n_collocation=2048, n_bc=0, bc_points=None,
                 pde_weight=1.0, bc_weight=0.0, sampler=None, dtype=torch.float64):
        super().__init__(getattr(kernel,'base_model', getattr(kernel,'model', kernel)))
        self.Kern = _TraceKernelView(kernel)
        self.n_collocation=int(n_collocation); self.n_bc=int(n_bc)
        self.bc_points=bc_points; self.pde_weight=float(pde_weight); self.bc_weight=float(bc_weight)
        self.sampler=sampler; self.dtype=dtype
        self._x=None; self._xbc=None
        self._cached_map = None              # LOCAL analytic map (OSTP→TSOP) on the right device
        self._cached_dimension_map = None    # LOCAL dimension tags (same length as _cached_map)

        self.uses_dataloader = False
        self.residual_rows_change_on_prepare = True

    # ``SegmentedAdaptor`` exposes fused normal and multi-direction products for
    # the wrapped *value* model.  A PDE cache contains a different residual map,
    # so silently inheriting those methods would bypass ``pde_residual`` and its
    # JVP/VJP.  PDE providers may opt back in only by overriding these methods
    # with operator-aware implementations.
    def normal_matvec(self, *args, **kwargs):
        raise NotImplementedError("PDE providers require an operator-aware normal_matvec")

    def normal_matmat(self, *args, **kwargs):
        raise NotImplementedError("PDE providers require an operator-aware normal_matmat")

    def jvp_multi(self, *args, **kwargs):
        raise NotImplementedError("PDE providers require an operator-aware jvp_multi")

    def vjp_multi(self, *args, **kwargs):
        raise NotImplementedError("PDE providers require an operator-aware vjp_multi")

    def jvp_multi_all(self, *args, **kwargs):
        raise NotImplementedError("PDE providers require an operator-aware jvp_multi_all")

    def vjp_multi_all(self, *args, **kwargs):
        raise NotImplementedError("PDE providers require an operator-aware vjp_multi_all")

    def normal_equations(self, *args, **kwargs):
        raise NotImplementedError("PDE providers require operator-aware normal_equations")

    def _infer_block_size(self, bm, seg_all):
        blk = getattr(bm, "size_per_segment", None)
        if isinstance(blk, int) and blk > 0:
            return blk
        # Fallback: infer from TSOP count and #segments (assumes homogeneous segments)
        try:
            S = int(seg_all.numel())
            if S > 0:
                P_total = self._tsop_count(bm)
                if P_total % S == 0:
                    return P_total // S
        except Exception:
            pass
        return None

    def _ensure_global_map(self):
        bm = self.base_model
        if hasattr(bm, "build_global_map_for_all_segments"):
            dev = self._param_device()

            # Reuse epoch ordering if present, else enumerate all
            if hasattr(bm, "_segments_for_epoch"):
                seg_all = bm._segments_for_epoch.to(dev)
            else:
                seg_all = self._segments_or_all(dev, segments=None).to(dev)

            blk = self._infer_block_size(bm, seg_all)

            # Try with a block-size hint if we have one; otherwise let the base decide.
            built = False
            if blk is not None:
                try:
                    bm.build_global_map_for_all_segments(seg_all, block_size=blk)
                    built = True
                except TypeError:
                    try:
                        bm.build_global_map_for_all_segments(seg_all, segment_block_size=blk)
                        built = True
                    except TypeError:
                        built = False
            if not built:
                # Last attempt: no hint; many bases can deduce the right layout.
                bm.build_global_map_for_all_segments(seg_all)

            if hasattr(bm, "all_global_map"):
                # keep LOCAL tensors (no lifting here)
                self._cached_map = bm.all_global_map.to(device=dev, dtype=torch.long)
                if hasattr(bm, "all_dimension_map"):
                    self._cached_dimension_map = bm.all_dimension_map.to(device=dev, dtype=torch.long)
                else:
                    self._cached_dimension_map = None
                self.segments = seg_all
                return self._cached_map
        return None

    def _tsop_count(self, model):
        if hasattr(model, "get_parameters"):
            a,b,c,K = model.get_parameters()
            return sum(t.numel() for t in (a+b+c+K))
        # generic fallback
        return sum(p.numel() for p in model.parameters())

    def _full_param_source(self):
        """
        Pick the module that should provide trainable parameters.

        For composite kernels (e.g. DualSegmentedAdaptor), `self.model` may be a
        non-Module proxy exposing only a subset of parameters through
        `named_parameters()`. In that case, prefer `Kern.target`, which is the
        actual adaptor module owning all trainable leaves.
        """
        target = getattr(self.Kern, "target", None)
        if not isinstance(target, torch.nn.Module):
            return None

        try:
            n_target = sum(p.numel() for p in target.parameters())
        except Exception:
            return None

        try:
            n_model = sum(
                p.numel()
                for _, p in self.model.named_parameters()
                if getattr(p, "requires_grad", True)
            )
        except Exception:
            n_model = -1

        return target if n_target > n_model else None

    def parameters(self, recurse: bool = True):
        src = self._full_param_source()
        if src is not None:
            try:
                return src.parameters(recurse=recurse)
            except TypeError:
                return src.parameters()
        return super().parameters(recurse=recurse)

    def named_parameters(self, *args, **kwargs):
        src = self._full_param_source()
        if src is not None:
            for name, p in src.named_parameters(*args, **kwargs):
                yield f"kernel.{name}", p
            return
        for name, p in super().named_parameters(*args, **kwargs):
            yield name, p

    def num_parameters(self):
        # Composite (dual) base: sum stage counts
        bm = self.base_model
        if hasattr(bm, 'stage0') and hasattr(bm, 'stage1'):
            s0 = getattr(bm.stage0, 'base_model', bm.stage0)
            s1 = getattr(bm.stage1, 'base_model', bm.stage1)
            return self._tsop_count(s0) + self._tsop_count(s1)

        # Prefer the canonical map length if we've just built it
        idx = self._ensure_global_map()
        if idx is not None:
            return int(idx.numel())

        # Fallback: plain TSOP count on the base model (includes time_basis_dim)
        return self._tsop_count(bm)

    def _param_device(self):
        for obj in (getattr(self.Kern, 'target', None),
                    getattr(self.Kern, 'base',   None),
                    getattr(self, 'model',    None),
                    getattr(self, 'base_model', None)):
            if obj is None: continue
            try:
                p = next(obj.parameters()); return p.device
            except StopIteration:
                continue
        if getattr(self, "_x", None) is not None: return self._x.device
        return torch.device('cpu')

    def _Nx(self):   return self.Kern.Nx_size
    def _nout(self): return self.Kern.Nout_size

    def _sample_x(self, n, device):
        Nx=self._Nx()
        if self.sampler is None: return torch.rand(n, Nx, device=device, dtype=self.dtype)
        return self.sampler(n, Nx, device, self.dtype)

    def prepare_epoch(self, epoch:int, *, device):
        # Ensure dual/stacked adaptors have their internal splits/maps ready
        self._ensure_global_map()
        self._x=self._sample_x(self.n_collocation, device)
        if self.bc_weight>0.0 and self.n_bc>0:
            if self.bc_points is None:
                assert self._Nx()==1, "default BC points only for 1D"
                left=torch.zeros(self.n_bc//2 + self.n_bc%2, 1, device=device, dtype=self.dtype)
                right=torch.ones(self.n_bc//2, 1, device=device, dtype=self.dtype)
                self._xbc=torch.cat([left,right],0)
            else:
                pts=torch.as_tensor(self.bc_points, device=device, dtype=self.dtype)
                if pts.ndim==1: pts=pts[:,None]
                reps=max(1, int((self.n_bc+len(pts)-1)//len(pts)))
                self._xbc=pts.repeat(reps,1)[:self.n_bc]
        else:
            self._xbc=None
        return True

    def _segments_or_all(self, device, segments):
        if segments is not None:
            return torch.as_tensor(segments, device=device)
        S = self.Kern.num_segments
        if isinstance(S, int) and S>0:
            return torch.arange(S, device=device)
        # last resort: try to look at a parameter with trailing S
        try:
            for _,p in self.base_model.named_parameters():
                if p.ndim>=1 and p.shape[-1]>1:
                    return torch.arange(p.shape[-1], device=device)
        except Exception: pass
        raise RuntimeError("Could not determine total #segments; expose `.num_segments` on the kernel.")

    def _get_model_cache(self, x, segments=None, y=None):
        B, O = x.size(0), self._nout()
        y = torch.zeros(B, O, device=x.device, dtype=x.dtype) if y is None else y
        seg = self._segments_or_all(x.device, segments)
        mc  = self.Kern.build_cache((x, y), segments=seg)
        mc.setdefault('segments', seg)

        # --- ensure a trace projection is present for trace-aware PDE paths ---
        # Only add if missing; shape (B, 1, Nx, Nx).
        if 'trace_projection' not in mc:
            Nx = self._Nx()
            I  = torch.eye(Nx, device=x.device, dtype=x.dtype).view(1, 1, Nx, Nx)
            mc['trace_projection'] = I.expand(B, 1, Nx, Nx).contiguous()

        return mc

    def pde_residual(self, x, model_cache): raise NotImplementedError
    def bc_target(self, x_bc): return torch.zeros(x_bc.size(0), self._nout(), device=x_bc.device, dtype=x_bc.dtype)

    def _forward_kernel(self, X):
        bm = (getattr(self.Kern, 'target', None)
           or getattr(self.Kern, 'base',   None)
           or getattr(self,     'base_model', None)
           or getattr(self,     'model', None))
        if bm is None:
            return self.Kern.forward(X)

        Nx = int(getattr(bm, 'Nx_size', 1))
        if bool(getattr(bm, 'time_conditioned', False)) and X.ndim == 2 and X.size(1) >= Nx + 1:
            x = X[:, :Nx]
            t = X[:, Nx:Nx+1]
            return bm(x, t)

        return self.Kern.forward(X)

    def build_cache(self, data=None, segments=None, **kw):
        x = self._x
        mc_pde = self._get_model_cache(x, segments=segments)
        r_pde  = self.pde_residual(x, mc_pde)

        Bp, Op = x.size(0), mc_pde['O']
        y_pde  = torch.zeros(Bp, Op, device=x.device, dtype=x.dtype)   # MatFreeJTJ expects y

        if self._xbc is not None and self.bc_weight > 0.0:
            xbc   = self._xbc
            ybc   = self.bc_target(xbc)
            mc_bc = self._get_model_cache(xbc, segments=segments, y=ybc)
            u_bc  = self._forward_kernel(xbc)
            r_bc  = ybc - u_bc    # residual semantics
            r = torch.cat([self.pde_weight*r_pde.reshape(-1), self.bc_weight*r_bc.reshape(-1)])
            n_bc = r_bc.numel()
        else:
            xbc = None; mc_bc = None; r = (self.pde_weight*r_pde.reshape(-1)); n_bc = 0

        return {
            'x': x, 'y': y_pde, 'model_cache_pde': mc_pde, 'xbc': xbc, 'model_cache_bc': mc_bc, 'r': r,
            'S': mc_pde['S'], 'Pseg': mc_pde['Pseg'], 'O': mc_pde['O'],
            'n_pde': r_pde.numel(), 'n_bc': n_bc, 'SegmentedModel': True,
        }

    def residuals(self, cache, data=None, track_grad=False, **kw):
        r = cache['r']; return r if track_grad else r.detach()

    @torch.no_grad()
    def spla_parameter_blocks(self, cache=None, solved_context=None):
        if not isinstance(cache, dict):
            return []
        mc = cache.get("model_cache_pde", cache)
        if not isinstance(mc, dict):
            return []
        return super().spla_parameter_blocks(mc, solved_context)

    @torch.no_grad()
    def spla_solver_blocks(self, cache=None, solved_context=None):
        return self.spla_parameter_blocks(cache, solved_context)

    @torch.no_grad()
    def spla_atomic_hinges(self, cache, solved_context=None):
        if not isinstance(cache, dict):
            return [], {}
        mc = cache.get("model_cache_pde", cache)
        if not isinstance(mc, dict):
            return [], {}
        if "x" not in mc and torch.is_tensor(cache.get("x", None)):
            mc = dict(mc)
            mc["x"] = cache["x"]
        if "sample_weights" not in mc:
            try:
                B = int(mc["x"].shape[0])
                O = int(mc.get("O", getattr(self.base_model, "Nout_size", 1)) or 1)
                w = float(getattr(self, "pde_weight", 1.0) or 1.0) ** 2
                mc = dict(mc)
                mc["sample_weights"] = torch.full((B, O), w, dtype=mc["x"].dtype, device=mc["x"].device)
            except Exception:
                pass
        descriptors, geometries = super().spla_atomic_hinges(mc, solved_context)
        return descriptors, geometries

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
        return None

    @torch.no_grad()
    def segment_block_normal(self, cache, *, normalize=True):
        """Decline value-model segment blocks for a PDE residual cache."""
        return None

    @torch.no_grad()
    def spla_diag_jtj(self, cache):
        """Decline the inherited value-model SPLA diagonal."""
        return None

    def spla_cache_semantics(self, cache=None):
        mc = cache.get("model_cache_pde", cache) if isinstance(cache, dict) else None
        sem = super().spla_cache_semantics(mc if isinstance(mc, dict) else None)
        hooks = dict(sem.get("hooks", {}) or {})
        hooks["spla_selected_normal"] = False
        hooks["spla_selected_normal_unavailable_reason"] = "pde_residual_requires_native_selected_normal"
        hooks["segment_block_normal"] = False
        hooks["segment_block_normal_unavailable_reason"] = "pde_residual_requires_native_segment_blocks"
        hooks["spla_diag_jtj"] = False
        hooks["spla_diag_jtj_unavailable_reason"] = "pde_residual_requires_native_diagonal"
        return {
            **sem,
            "provider": type(self).__name__,
            "base_provider": "SegmentedAdaptor",
            "residual_family": "pde",
            "hooks": hooks,
        }

    # ---- Laplacian Jᵀ·w and J·v (prefer trace fast-path) -------------------
    def _laplacian_projection(self, mc, w_scalar):
        Nx=self._Nx(); I=torch.eye(Nx, device=mc['x'].device, dtype=mc['x'].dtype).view(1,1,Nx,Nx)
        return w_scalar.view(w_scalar.size(0), w_scalar.size(1), 1, 1)*I

    def _pde_bc_counts(self, cache):
        mc_pde = cache['model_cache_pde']; f_pde = mc_pde['f']
        if f_pde.dim() == 1: Bp, Op = int(f_pde.shape[0]), 1
        elif f_pde.dim() == 2: Bp, Op = int(f_pde.shape[0]), int(f_pde.shape[1])
        else: raise RuntimeError(f"PDE 'f' bad shape {tuple(f_pde.shape)}")
        n_pde = Bp * Op
        mc_bc = cache.get('model_cache_bc', None)
        Bb = Ob = n_bc = 0
        if mc_bc is not None and self.bc_weight != 0.0:
            f_bc = mc_bc['f']
            if f_bc.numel() > 0:
                if f_bc.dim() == 1: Bb, Ob = int(f_bc.shape[0]), 1
                elif f_bc.dim() == 2: Bb, Ob = int(f_bc.shape[0]), int(f_bc.shape[1])
                else: raise RuntimeError(f"BC 'f' bad shape {tuple(f_bc.shape)}")
                n_bc = Bb * Ob
        return (Bp, Op, n_pde, Bb, Ob, n_bc)

    def vjp(self, cache, v, out_dim=None):
        if v is None:
            P = int(self.num_parameters())
            return torch.zeros(1, P, device=cache['x'].device, dtype=cache['x'].dtype)
        Bp, Op, n_pde, Bb, Ob, n_bc = self._pde_bc_counts(cache)
        mc_pde = cache['model_cache_pde']; mc_bc = cache.get('model_cache_bc', None)
        flat = v.reshape(-1)
        if n_pde and n_bc and flat.numel() == n_pde + n_bc:
            w_pde = flat[:n_pde].view(Bp, Op); w_bc = flat[n_pde:].view(Bb, Ob)
        elif flat.numel() == n_pde:
            w_pde = flat.view(Bp, Op); w_bc = None
        elif n_bc and flat.numel() == n_bc:
            w_pde = None; w_bc = flat.view(Bb, Ob)
        else:
            raise RuntimeError(f"PDE vjp: unexpected weight length {flat.numel()} "
                               f"(expected {n_pde}, {n_bc}, or {n_pde+n_bc}; "
                               f"Bp={Bp}, Op={Op}, Bb={Bb}, Ob={Ob}).")
        g = 0
        if w_pde is not None: g = g + self.pde_weight * self.Kern.tr_vjp(mc_pde, w_pde, out_dim)
        if w_bc  is not None:
            g_fn = getattr(self.Kern.base, 'analytic_vjp_from_cache', None) or getattr(self.Kern.target, 'vjp')
            g = g - self.bc_weight * g_fn(mc_bc, w_bc, out_dim)
        return g

    def jvp(self, cache, v, out_dim=None):
        mc_pde = cache['model_cache_pde']

        # normalize to (B,1)
        def _as_col(t):
            if t is None:
                return None
            if t.dim() == 0:
                return t.view(1, 1)
            if t.dim() == 1:
                return t.unsqueeze(1)
            return t  # assume already (B,1) or (B,O)

        # --- always produce a scalar Laplacian JVP (B,1) ---
        def _laplacian_jvp_via_model(mc, v, out_dim):
            get = self.Kern._get
            if hasattr(self.Kern, "tr_jvp"):
                return self.Kern.tr_jvp(mc, v, out_dim)  # expect (B,1) but normalize anyway
            try:
                fn_trace = get('grad_grad_trace_analytic_jvp_from_cache')
                return fn_trace(mc, v, out_dim)         # (B,1)
            except Exception:
                pass
            H = get('grad_grad_analytic_jvp_from_cache')(mc, v, out_dim)  # (B,1,Nx,Nx) or (B,1)
            if H.dim() == 4:
                return H.diagonal(0, -2, -1).sum(-1)   # → (B,1)
            if H.dim() == 2:
                return H                                # already (B,1)
            raise RuntimeError(f"Unexpected shape from grad_grad_analytic_jvp_from_cache: {tuple(H.shape)}")

        g_pde = _as_col(_laplacian_jvp_via_model(mc_pde, v, out_dim))
        g     = self.pde_weight * g_pde

        # Append BC rows (if any) using the plain analytic JVP on the BC cache
        mc_bc = cache.get('model_cache_bc', None)
        if mc_bc is not None and self.bc_weight != 0.0 and mc_bc['f'].numel() > 0:
            j_fn = getattr(self.Kern.base, 'analytic_jvp_from_cache', None) or getattr(self.Kern.target, 'jvp')
            g_bc = _as_col(j_fn(mc_bc, v, out_dim))
            g    = torch.cat([g, - self.bc_weight * g_bc], dim=0)  # residual JVP: −(J_f·v)

        return g

    # ---- Generic fallbacks: assemble JᵀJ via JVP/VJP --------------------------------
    def _diag_by_jvp(self, cache, out_dim=None):
        P = int(self.num_parameters())
        dev = self._param_device()
        dtype = cache['y'].dtype if 'y' in cache else torch.float64
        d = torch.empty(P, device=dev, dtype=dtype)
        # standard basis columns (one-by-one is fine for P~1e2)
        v = torch.zeros(P, device=dev, dtype=dtype)
        for p in range(P):
            v.zero_(); v[p] = 1.0
            Jv = self.jvp(cache, v, out_dim=None)           # [n_rows, 1] or [n_rows] forcing scalar JVP return
            Jv = Jv.reshape(-1)
            d[p] = (Jv * Jv).sum()
        return d

    def _dense_by_jvp(self, cache, out_dim=None):
        P = int(self.num_parameters())
        dev = self._param_device()
        dtype = cache['y'].dtype if 'y' in cache else torch.float64
        H = torch.empty(P, P, device=dev, dtype=dtype)
        v = torch.zeros(P, device=dev, dtype=dtype)
        for p in range(P):
            v.zero_(); v[p] = 1.0
            Jv = self.jvp(cache, v, out_dim=None)                # [n_rows, 1]    forcing scalar JVP return
            col = self.vjp(cache, Jv, out_dim=None).reshape(-1)  # [P]            forcing scalar JVP return
            H[:, p] = col
        # H = 0.5*(H + H.T) # could also symmetrize tiny numerical asymmetries
        return H

    def _prefer_row_vjp_assembly(self, cache, *, max_rows=512):
        n_rows = int(cache['r'].numel())
        return n_rows > 0 and n_rows <= int(self.num_parameters()) and n_rows <= int(max_rows)

    def _row_jacobian_by_vjp(self, cache, out_dim=None):
        n_rows = int(cache['r'].numel())
        P = int(self.num_parameters())
        dev = cache['x'].device
        dtype = cache['r'].dtype if 'r' in cache else cache['y'].dtype
        rows = torch.empty(n_rows, P, device=dev, dtype=dtype)
        e = torch.zeros(n_rows, device=dev, dtype=dtype)
        for i in range(n_rows):
            e.zero_()
            e[i] = 1.0
            rows[i] = self.vjp(cache, e, out_dim=out_dim).reshape(-1)
        return rows.contiguous()

    def jacobian(self, cache, out_dim=None):
        """Assemble the PDE residual Jacobian, never the wrapped value Jacobian."""
        return self._row_jacobian_by_vjp(cache, out_dim=out_dim)

    def _diag_by_rows_vjp(self, cache, out_dim=None):
        rows = self._row_jacobian_by_vjp(cache, out_dim=out_dim)
        return (rows * rows).sum(dim=0).contiguous()

    def _dense_by_rows_vjp(self, cache, out_dim=None):
        rows = self._row_jacobian_by_vjp(cache, out_dim=out_dim)
        return rows.t().matmul(rows).contiguous()

    def diag(self, cache, out_dim=None, **kw):
        mc_pde = cache['model_cache_pde']
        try:
            if self.Kern.has_trace():
                d = (self.pde_weight**2) * self.Kern.tr_Hdiag(mc_pde, out_dim)
            else:
                d = (self.pde_weight**2) * self.Kern.gg_Hdiag(mc_pde, out_dim)
            mc_bc = cache.get('model_cache_bc', None)
            if mc_bc is not None and self.bc_weight != 0.0 and mc_bc['f'].numel() > 0:
                d = d + (self.bc_weight**2) * self.Kern._get('analytic_Hessian_diag_from_cache')(mc_bc, out_dim)
            return d
        except (KeyError, AttributeError, TypeError):
            # If a composite slips through, compute diag(JᵀJ) via column JVPs.
            return self._diag_by_jvp(cache, out_dim)

    def dense(self, cache, out_dim=None, **kw):
        mc_pde = cache['model_cache_pde']
        try:
            if self.Kern.has_trace():
                H = (self.pde_weight**2) * self.Kern.tr_H(mc_pde, out_dim)
            else:
                H = (self.pde_weight**2) * self.Kern.gg_H(mc_pde, out_dim)
            mc_bc = cache.get('model_cache_bc', None)
            if mc_bc is not None and self.bc_weight != 0.0 and mc_bc['f'].numel() > 0:
                H = H + (self.bc_weight**2) * self.Kern._get('analytic_Hessian_from_cache')(mc_bc, out_dim)
            return H
        except (KeyError, AttributeError, TypeError):
            # Composite caches (Dual*) will not satisfy the single-model trace assumptions
            H = (self.pde_weight**2) * self.Kern.gg_H(mc_pde, out_dim)
            mc_bc = cache.get('model_cache_bc', None)
            if mc_bc is not None and self.bc_weight != 0.0 and mc_bc['f'].numel() > 0:
                H = H + (self.bc_weight**2) * self.Kern._get('analytic_Hessian_from_cache')(mc_bc, out_dim)
            return H

    def blocks(self, *a, **k):
        # Emit LOCAL maps; the optimiser lifts them to UNIVERSAL via provider_offset.
        dev = self._param_device()
        bm  = self.base_model

        # Special handling for DualSegmentedAdaptor: TSOP = [stage0 | stage1] contiguous
        if hasattr(bm, 'stage0') and hasattr(bm, 'stage1'):
            s0 = getattr(bm.stage0, 'base_model', bm.stage0)
            s1 = getattr(bm.stage1, 'base_model', bm.stage1)

            seg_all = self._segments_or_all(dev, segments=None).to(dev)

            def _build_map(stage_bm):
                blk = getattr(stage_bm, "Psm", None)
                try:
                    if blk is not None:
                        stage_bm.build_global_map_for_all_segments(seg_all, block_size=blk)
                    else:
                        stage_bm.build_global_map_for_all_segments(seg_all)
                except TypeError:
                    if blk is not None:
                        stage_bm.build_global_map_for_all_segments(seg_all, segment_block_size=blk)
                    else:
                        stage_bm.build_global_map_for_all_segments(seg_all)
                return getattr(stage_bm, 'all_global_map', None), getattr(stage_bm, 'all_dimension_map', None)

            idx0, dm0 = _build_map(s0)   # LOCAL OSTP→TSOP and dimension tags for stage-0
            idx1, dm1 = _build_map(s1)   # LOCAL OSTP→TSOP and dimension tags for stage-1

            P0 = self._tsop_count(s0)
            P1 = self._tsop_count(s1)
            g  = torch.arange(P0 + P1, device=dev, dtype=torch.long)  # LOCAL “global_map”: identity in OSTP

            if idx0 is not None and idx1 is not None:
                idx = torch.empty(P0 + P1, dtype=torch.long, device=dev)
                idx[:P0] = idx0.to(device=dev, dtype=torch.long)         # stage-0 TSOP columns
                idx[P0:] = P0 + idx1.to(device=dev, dtype=torch.long)    # stage-1 TSOP columns (shift by P0)
            else:
                idx = g

            # dimension_map: prefer concatenation of stage maps if available; else mark non‑separable (all -1)
            if dm0 is not None and dm1 is not None and int(dm0.numel()) == P0 and int(dm1.numel()) == P1:
                dim_map = torch.cat([
                    dm0.to(device=dev, dtype=torch.long),
                    dm1.to(device=dev, dtype=torch.long)
                ])
            else:
                dim_map = torch.full((P0 + P1,), -1, dtype=torch.long, device=dev)

            yield dict(
                segments      = None,
                global_map    = g,        # LOCAL OSTP indices (identity)
                analytic_map  = idx,      # LOCAL TSOP columns (stage0 | stage1)
                dimension_map = dim_map,  # LOCAL dimension tags
                owner         = id(self),
                weight        = 1.0,
            )
            return

        # --- Default path (single segmented model or other stacks) ---
        idx = self._ensure_global_map()  # LOCAL OSTP→TSOP
        if idx is not None:
            idx = idx.to(device=dev, dtype=torch.long)
            P   = int(idx.numel())
            g   = idx                                          # *** key change: mirror SegmentedAdaptor
            an_map = idx
        else:
            P   = self.num_parameters()
            g   = torch.arange(P, device=dev, dtype=torch.long)
            an_map = g

        # dimension_map: prefer cached base-model map; else non‑separable
        if (self._cached_dimension_map is not None) and (int(self._cached_dimension_map.numel()) == P):
            dim_map = self._cached_dimension_map.to(device=dev, dtype=torch.long)
        else:
            dim_map = torch.full((P,), -1, dtype=torch.long, device=dev)

        yield dict(
            segments      = None,
            global_map    = g,        # LOCAL OSTP→TSOP (same as SegmentedAdaptor)
            analytic_map  = an_map,   # LOCAL OSTP→TSOP (identical)
            dimension_map = dim_map,  # LOCAL dimension tags
            owner         = id(self),
            weight        = 1.0,
        )


@dataclass(frozen=True)
class LinearJetCoefficients:
    """Parameter-independent coefficients for a scalar linear PDE residual.

    The residual convention is

    ``a0*u + a1·grad(u) + A2:Hess(u) - forcing``.

    ``A2:Hess(u)`` contracts both matrix axes.  Consequently, symmetric
    off-diagonal coefficients contribute twice, once for each matrix entry.
    A scalar ``A2`` is interpreted as that scalar times the identity.
    """

    a0: torch.Tensor | float | None = None
    a1: torch.Tensor | None = None
    A2: torch.Tensor | float | None = None
    forcing: torch.Tensor | float = 0.0


class LinearJetPDESegmentedAdaptor(PDESegmentedAdaptor):
    """Analytic adaptor for scalar PDEs linear in ``u``, ``grad(u)`` and ``Hess(u)``.

    Coefficients may vary with the collocation coordinate but must not depend on
    trainable parameters.  Time is treated like any other input coordinate, so
    parabolic and hyperbolic linear operators fit the same interface.
    """

    _JET_CACHE_KEY = "_linear_jet_coefficients"

    def __init__(
        self,
        kernel,
        *,
        coefficient_fn: Callable[[torch.Tensor], LinearJetCoefficients | Mapping[str, object]] | None = None,
        **kwargs,
    ):
        super().__init__(kernel, **kwargs)
        if self._nout() != 1:
            raise NotImplementedError(
                "LinearJetPDESegmentedAdaptor v1 supports one model output; "
                "coupled-system jets require an explicit output-coupling contract."
            )
        self.coefficient_fn = coefficient_fn

    def linear_jet_coefficients(self, x: torch.Tensor) -> LinearJetCoefficients | Mapping[str, object]:
        if self.coefficient_fn is None:
            raise NotImplementedError(
                "Provide coefficient_fn=... or override linear_jet_coefficients(x)."
            )
        return self.coefficient_fn(x)

    @staticmethod
    def _coefficient_tensor(value, x: torch.Tensor, name: str) -> torch.Tensor:
        tensor = torch.as_tensor(value, device=x.device, dtype=x.dtype)
        if tensor.requires_grad:
            raise ValueError(
                f"Linear jet coefficient {name!r} requires gradients. "
                "V1 coefficients must be independent of trainable parameters."
            )
        return tensor

    @classmethod
    def _scalar_field(cls, value, x: torch.Tensor, name: str) -> torch.Tensor:
        B = int(x.size(0))
        tensor = cls._coefficient_tensor(value, x, name)
        if tensor.ndim == 0:
            tensor = tensor.view(1, 1)
        elif tensor.ndim == 1:
            if tensor.numel() == 1:
                tensor = tensor.view(1, 1)
            elif tensor.numel() == B:
                tensor = tensor.view(B, 1)
            else:
                raise ValueError(f"{name} must be scalar or have B={B} entries; got {tuple(tensor.shape)}")
        elif tensor.ndim != 2 or tensor.size(1) != 1 or tensor.size(0) not in (1, B):
            raise ValueError(f"{name} must broadcast to [B,1] with B={B}; got {tuple(tensor.shape)}")
        return tensor.expand(B, 1).contiguous()

    @classmethod
    def _gradient_field(cls, value, x: torch.Tensor) -> torch.Tensor:
        B, Nx = int(x.size(0)), int(x.size(1))
        tensor = cls._coefficient_tensor(value, x, "a1")
        if tensor.ndim == 1 and tensor.numel() == Nx:
            tensor = tensor.view(1, 1, Nx)
        elif tensor.ndim == 2 and tensor.size(1) == Nx and tensor.size(0) in (1, B):
            tensor = tensor.unsqueeze(1)
        elif tensor.ndim != 3 or tensor.size(1) != 1 or tensor.size(2) != Nx or tensor.size(0) not in (1, B):
            raise ValueError(f"a1 must broadcast to [B,1,Nx]=[{B},1,{Nx}]; got {tuple(tensor.shape)}")
        return tensor.expand(B, 1, Nx).contiguous()

    @classmethod
    def _hessian_field(cls, value, x: torch.Tensor) -> torch.Tensor:
        B, Nx = int(x.size(0)), int(x.size(1))
        tensor = cls._coefficient_tensor(value, x, "A2")
        if tensor.ndim == 0 or (tensor.ndim == 1 and tensor.numel() == 1):
            scale = tensor.reshape(1, 1, 1, 1)
            eye = torch.eye(Nx, device=x.device, dtype=x.dtype).view(1, 1, Nx, Nx)
            tensor = scale * eye
        elif tensor.ndim == 2 and tuple(tensor.shape) == (Nx, Nx):
            tensor = tensor.view(1, 1, Nx, Nx)
        elif tensor.ndim == 3 and tensor.size(0) in (1, B) and tuple(tensor.shape[-2:]) == (Nx, Nx):
            tensor = tensor.unsqueeze(1)
        elif (
            tensor.ndim != 4
            or tensor.size(0) not in (1, B)
            or tensor.size(1) != 1
            or tuple(tensor.shape[-2:]) != (Nx, Nx)
        ):
            raise ValueError(f"A2 must broadcast to [B,1,Nx,Nx]=[{B},1,{Nx},{Nx}]; got {tuple(tensor.shape)}")
        tensor = tensor.expand(B, 1, Nx, Nx)
        return (0.5 * (tensor + tensor.transpose(-1, -2))).contiguous()

    def _jet_coefficients(self, x: torch.Tensor, mc: dict) -> LinearJetCoefficients:
        cached = mc.get(self._JET_CACHE_KEY)
        if isinstance(cached, LinearJetCoefficients):
            return cached

        raw = self.linear_jet_coefficients(x)
        if isinstance(raw, Mapping):
            raw = LinearJetCoefficients(
                a0=raw.get("a0"),
                a1=raw.get("a1"),
                A2=raw.get("A2"),
                forcing=raw.get("forcing", 0.0),
            )
        if not isinstance(raw, LinearJetCoefficients):
            raise TypeError(
                "linear_jet_coefficients must return LinearJetCoefficients or a mapping "
                "with keys a0, a1, A2, forcing."
            )
        if raw.a0 is None and raw.a1 is None and raw.A2 is None:
            raise ValueError("A linear jet operator needs at least one of a0, a1, or A2.")

        coeffs = LinearJetCoefficients(
            a0=None if raw.a0 is None else self._scalar_field(raw.a0, x, "a0"),
            a1=None if raw.a1 is None else self._gradient_field(raw.a1, x),
            A2=None if raw.A2 is None else self._hessian_field(raw.A2, x),
            forcing=self._scalar_field(raw.forcing, x, "forcing"),
        )
        mc[self._JET_CACHE_KEY] = coeffs
        if coeffs.A2 is not None:
            mc["trace_projection"] = coeffs.A2
        return coeffs

    @staticmethod
    def _as_scalar_output(value: torch.Tensor, B: int, name: str) -> torch.Tensor:
        value = torch.as_tensor(value)
        if value.ndim == 1 and value.numel() == B:
            return value.view(B, 1)
        if value.ndim == 2 and tuple(value.shape) == (B, 1):
            return value
        raise RuntimeError(f"{name} must have shape [B] or [B,1] for B={B}; got {tuple(value.shape)}")

    @staticmethod
    def _as_scalar_gradient(value: torch.Tensor, B: int, Nx: int, name: str) -> torch.Tensor:
        value = torch.as_tensor(value)
        if value.ndim == 2 and tuple(value.shape) == (B, Nx):
            return value.unsqueeze(1)
        if value.ndim == 3 and tuple(value.shape) == (B, 1, Nx):
            return value
        raise RuntimeError(
            f"{name} must have shape [B,Nx] or [B,1,Nx] for B={B}, Nx={Nx}; got {tuple(value.shape)}"
        )

    def _gradient_from_cache(self, mc: dict) -> torch.Tensor:
        grad_fn = getattr(self.Kern.target, "grad", None)
        if callable(grad_fn):
            try:
                return grad_fn(mc)
            except TypeError:
                pass
        return self.Kern.grad(mc["x"])

    def _gradient_parameter_product(self, name: str, mc: dict, *args, **kwargs):
        """Call a gradient-parameter product with a clear composite boundary."""
        try:
            return self.Kern._get(name)(mc, *args, **kwargs)
        except KeyError as error:
            if mc.get("SegmentedModel") is False:
                raise NotImplementedError(
                    "Linear-jet a1 terms over composite kernels require "
                    "cache-compatible input-gradient parameter derivatives"
                ) from error
            raise

    def pde_residual(self, x: torch.Tensor, mc: dict) -> torch.Tensor:
        B, Nx = int(x.size(0)), int(x.size(1))
        coeffs = self._jet_coefficients(x, mc)
        residual = -coeffs.forcing
        if coeffs.a0 is not None:
            residual = residual + coeffs.a0 * self._as_scalar_output(mc["f"], B, "u")
        if coeffs.a1 is not None:
            grad = self._as_scalar_gradient(self._gradient_from_cache(mc), B, Nx, "grad(u)")
            residual = residual + (coeffs.a1 * grad).sum(dim=-1)
        if coeffs.A2 is not None:
            residual = residual + self._as_scalar_output(self.Kern.tr_val(mc), B, "A2:Hess(u)")
        return residual

    def _pde_jvp(self, mc: dict, v: torch.Tensor, out_dim=None) -> torch.Tensor:
        if out_dim not in (None, 0):
            raise IndexError("LinearJetPDESegmentedAdaptor has only output 0.")
        if v.ndim != 1:
            raise NotImplementedError("Use column-wise JVPs for multi-direction linear-jet products.")
        x = mc["x"]
        B, Nx = int(x.size(0)), int(x.size(1))
        coeffs = self._jet_coefficients(x, mc)
        result = x.new_zeros(B, 1)
        if coeffs.a0 is not None:
            fn = self.Kern._get("analytic_jvp_from_cache")
            result = result + coeffs.a0 * self._as_scalar_output(fn(mc, v, out_dim), B, "u JVP")
        if coeffs.a1 is not None:
            grad_jvp = self._as_scalar_gradient(
                self._gradient_parameter_product(
                    "grad_analytic_jvp_from_cache", mc, v, out_dim
                ),
                B,
                Nx,
                "grad(u) JVP",
            )
            result = result + (coeffs.a1 * grad_jvp).sum(dim=-1)
        if coeffs.A2 is not None:
            result = result + self._as_scalar_output(self.Kern.tr_jvp(mc, v, out_dim), B, "A2:Hess(u) JVP")
        return result

    def jvp(self, cache, v, out_dim=None):
        j = self.pde_weight * self._pde_jvp(cache["model_cache_pde"], v, out_dim=out_dim)
        mc_bc = cache.get("model_cache_bc")
        if mc_bc is not None and self.bc_weight != 0.0 and mc_bc["f"].numel() > 0:
            fn = self.Kern._get("analytic_jvp_from_cache")
            j_bc = self._as_scalar_output(fn(mc_bc, v, out_dim), int(mc_bc["x"].size(0)), "BC JVP")
            j = torch.cat([j, -self.bc_weight * j_bc], dim=0)
        return j

    @staticmethod
    def _sum_parameter_products(*parts):
        result = None
        for part in parts:
            if part is not None:
                result = part if result is None else result + part
        return result

    def _pde_vjp(self, mc: dict, w: torch.Tensor, out_dim=None) -> torch.Tensor:
        if out_dim not in (None, 0):
            raise IndexError("LinearJetPDESegmentedAdaptor has only output 0.")
        x = mc["x"]
        B = int(x.size(0))
        w = self._as_scalar_output(w, B, "PDE cotangent")
        coeffs = self._jet_coefficients(x, mc)
        g0 = g1 = g2 = None
        if coeffs.a0 is not None:
            g0 = self.Kern._get("analytic_vjp_from_cache")(
                mc, coeffs.a0.conj() * w, out_dim
            )
        if coeffs.a1 is not None:
            g1 = self._gradient_parameter_product(
                "grad_analytic_vjp_from_cache",
                mc,
                coeffs.a1.conj() * w.unsqueeze(-1),
                out_dim,
            )
        if coeffs.A2 is not None:
            adjoint_cache = dict(mc)
            adjoint_cache["trace_projection"] = coeffs.A2.conj()
            g2 = self.Kern.tr_vjp(adjoint_cache, w, out_dim)
        result = self._sum_parameter_products(g0, g1, g2)
        if result is None:
            raise RuntimeError("Linear jet VJP has no active operator component.")
        return result

    def vjp(self, cache, v, out_dim=None):
        if v is None:
            return super().vjp(cache, v, out_dim=out_dim)
        Bp, Op, n_pde, Bb, Ob, n_bc = self._pde_bc_counts(cache)
        if Op != 1 or (n_bc and Ob != 1):
            raise RuntimeError("LinearJetPDESegmentedAdaptor v1 requires scalar residual rows.")
        flat = v.reshape(-1)
        if flat.numel() == n_pde + n_bc:
            w_pde = flat[:n_pde].view(Bp, 1)
            w_bc = flat[n_pde:].view(Bb, 1) if n_bc else None
        elif flat.numel() == n_pde:
            w_pde, w_bc = flat.view(Bp, 1), None
        elif n_bc and flat.numel() == n_bc:
            w_pde, w_bc = None, flat.view(Bb, 1)
        else:
            raise RuntimeError(
                f"Linear jet VJP received {flat.numel()} weights; expected {n_pde}, {n_bc}, or {n_pde + n_bc}."
            )

        g_pde = None if w_pde is None else self.pde_weight * self._pde_vjp(
            cache["model_cache_pde"], w_pde, out_dim=out_dim
        )
        g_bc = None
        if w_bc is not None:
            g_bc = -self.bc_weight * self.Kern._get("analytic_vjp_from_cache")(
                cache["model_cache_bc"], w_bc, out_dim
            )
        return self._sum_parameter_products(g_pde, g_bc)

    @staticmethod
    def _as_row_jacobian(value: torch.Tensor, B: int, name: str) -> torch.Tensor:
        value = torch.as_tensor(value)
        if value.ndim == 2 and value.size(0) == B:
            return value
        if value.ndim == 3 and value.size(0) == B and value.size(1) == 1:
            return value[:, 0]
        raise RuntimeError(f"{name} must have shape [B,P] or [B,1,P]; got {tuple(value.shape)}")

    def _analytic_row_jacobian(self, cache, out_dim=None) -> torch.Tensor:
        if out_dim not in (None, 0):
            raise IndexError("LinearJetPDESegmentedAdaptor has only output 0.")
        mc = cache["model_cache_pde"]
        x = mc["x"]
        B = int(x.size(0))
        coeffs = self._jet_coefficients(x, mc)
        rows = None
        if coeffs.a0 is not None:
            fn = self.Kern._get("analytic_jacobian_from_cache")
            J0 = self._as_row_jacobian(fn(mc, out_dim=0), B, "u row Jacobian")
            rows = coeffs.a0 * J0
        if coeffs.a1 is not None:
            J1 = self._gradient_parameter_product(
                "grad_analytic_jacobian_from_cache", mc, out_dim=0
            )
            if J1.ndim != 3 or J1.size(0) != B or J1.size(1) != x.size(1):
                raise RuntimeError(f"grad(u) row Jacobian must have shape [B,Nx,P]; got {tuple(J1.shape)}")
            term = (coeffs.a1[:, 0, :, None] * J1).sum(dim=1)
            rows = term if rows is None else rows + term
        if coeffs.A2 is not None:
            fn = self.Kern._get("grad_grad_trace_analytic_jacobian_from_cache")
            J2 = self._as_row_jacobian(fn(mc, out_dim=0), B, "A2:Hess(u) row Jacobian")
            rows = J2 if rows is None else rows + J2
        if rows is None:
            raise RuntimeError("Linear jet row Jacobian has no active operator component.")

        blocks = [self.pde_weight * rows]
        mc_bc = cache.get("model_cache_bc")
        if mc_bc is not None and self.bc_weight != 0.0 and mc_bc["f"].numel() > 0:
            fn = self.Kern._get("analytic_jacobian_from_cache")
            Jbc = self._as_row_jacobian(
                fn(mc_bc, out_dim=0), int(mc_bc["x"].size(0)), "BC row Jacobian"
            )
            blocks.append(-self.bc_weight * Jbc)
        return torch.cat(blocks, dim=0).contiguous()

    def _combined_row_jacobian(self, cache, out_dim=None) -> torch.Tensor:
        try:
            return self._analytic_row_jacobian(cache, out_dim=out_dim)
        except (AttributeError, KeyError, NotImplementedError):
            # Composite adaptors can expose stage-local Jacobian methods that
            # cannot consume their composite cache. Their residual VJP remains
            # authoritative; each basis cotangent yields the conjugate row.
            return self._row_jacobian_by_vjp(cache, out_dim=out_dim).conj()

    def jacobian(self, cache, out_dim=None) -> torch.Tensor:
        """Return the residual Jacobian rather than the inherited value Jacobian."""
        return self._combined_row_jacobian(cache, out_dim=out_dim)

    def normal_equations(self, cache, rhs, out_dim=None):
        """Assemble a linear-jet ``J.T @ rhs`` and consistently weighted Gram."""
        gradient = self.vjp(cache, rhs, out_dim=out_dim)
        return gradient, self.dense(cache, out_dim=out_dim), self.diag(
            cache, out_dim=out_dim
        )

    def residuals_lm(self, _p, model_fn, data, track_grad=False):
        raise RuntimeError(
            "LinearJetPDESegmentedAdaptor has no value-model residuals_lm fallback; "
            "use its analytic residual/JVP/VJP paths."
        )

    @staticmethod
    def _weighted_rows(cache: dict, rows: torch.Tensor) -> torch.Tensor:
        weights = cache.get("sample_weights", None)
        if weights is None:
            return rows
        weights = torch.as_tensor(weights, device=rows.device, dtype=rows.real.dtype)
        if weights.ndim == 0:
            weights = weights.expand(rows.size(0))
        else:
            weights = weights.reshape(-1)
        if weights.numel() != rows.size(0):
            raise RuntimeError(
                f"Linear jet row weights have {weights.numel()} entries for {rows.size(0)} residual rows."
            )
        return weights.clamp_min(0).sqrt().to(rows.dtype).unsqueeze(1) * rows

    def _pure_hessian_operator(self, cache: dict) -> bool:
        coeffs = self._jet_coefficients(cache["model_cache_pde"]["x"], cache["model_cache_pde"])
        return coeffs.a0 is None and coeffs.a1 is None and coeffs.A2 is not None

    def diag(self, cache, out_dim=None, **kwargs):
        if self._pure_hessian_operator(cache) and cache.get("sample_weights") is None:
            return super().diag(cache, out_dim=out_dim, **kwargs)
        rows = self._weighted_rows(cache, self._combined_row_jacobian(cache, out_dim=out_dim))
        return (rows.conj() * rows).real.sum(dim=0).contiguous()

    def dense(self, cache, out_dim=None, **kwargs):
        if self._pure_hessian_operator(cache) and cache.get("sample_weights") is None:
            return super().dense(cache, out_dim=out_dim, **kwargs)
        rows = self._weighted_rows(cache, self._combined_row_jacobian(cache, out_dim=out_dim))
        return rows.mH.matmul(rows).contiguous()

class TimePDESegmentedAdaptor(PDESegmentedAdaptor):
    def __init__(self, kernel, *, ic_points=None, ic_weight=0.0, time_axis=-1, **kw):
        super().__init__(kernel, **kw)
        self.ic_points = ic_points; self.ic_weight=float(ic_weight); self.time_axis=int(time_axis)
        self._xic=None

    def ic_target(self, x_ic):
        return torch.zeros(x_ic.size(0), self._nout(), device=x_ic.device, dtype=x_ic.dtype)

    def prepare_epoch(self, epoch:int, *, device):
        changed = super().prepare_epoch(epoch, device=device)
        if self.ic_weight>0.0:
            if self.ic_points is None:
                B = max(1, self.n_collocation//8)
                Nx = self._Nx()
                x = torch.rand(B, Nx, device=device, dtype=self.dtype)
                x[..., self.time_axis] = 0.0
                self._xic = x
            else:
                pts=torch.as_tensor(self.ic_points, device=device, dtype=self.dtype)
                if pts.ndim==1: pts=pts[:,None]
                self._xic=pts
        else:
            self._xic=None
        return changed

    def build_cache(self, data=None, segments=None, **kw):
        base = super().build_cache(data, segments, **kw)
        if self._xic is not None and self.ic_weight>0.0:
            xic = self._xic; yic = self.ic_target(xic)
            mc_ic = self._get_model_cache(xic, segments=segments, y=yic)
            u_ic  = self.Kern.forward(xic); r_ic = yic - u_ic   # residual semantics
            base['r'] = torch.cat([base['r'], self.ic_weight*r_ic.reshape(-1)])
            base.update({'model_cache_ic': mc_ic, 'n_ic': r_ic.numel(), '_xic': xic})
        else:
            base.update({'model_cache_ic': None, 'n_ic': 0})
        return base

    def vjp(self, cache, w, out_dim=None, **kw):
        if w is None:
            P = int(self.num_parameters())
            return torch.zeros(1, P, device=cache['x'].device, dtype=cache['x'].dtype)

        n_ic = int(cache.get('n_ic', 0))
        flat = w.reshape(-1)
        _, _, n_pde, _, _, n_bc = self._pde_bc_counts(cache)
        n_base = n_pde + n_bc
        total = n_base + n_ic

        if flat.numel() == total:
            w_base = flat[:n_base] if n_base > 0 else None
            w_ic = flat[n_base:] if n_ic > 0 else None
        elif flat.numel() == n_base:
            w_base = flat
            w_ic = None
        elif n_ic > 0 and flat.numel() == n_ic:
            w_base = None
            w_ic = flat
        else:
            raise RuntimeError(
                f"TimePDE vjp: unexpected weight length {flat.numel()} "
                f"(expected {n_base}, {n_ic}, or {total}; "
                f"n_pde={n_pde}, n_bc={n_bc}, n_ic={n_ic})."
            )

        g = 0
        if w_base is not None and w_base.numel() > 0:
            g = g + PDESegmentedAdaptor.vjp(self, cache, w_base, out_dim=out_dim)
        if w_ic is not None and n_ic > 0 and self.ic_weight != 0.0:
            w_ic = w_ic.view(cache['_xic'].size(0), cache['O'])
            g = g - self.ic_weight * self.Kern._get('analytic_vjp_from_cache')(cache['model_cache_ic'], w_ic, out_dim)
        return g

    def jvp(self, cache, v, out_dim=None, **kw):
        j = super().jvp(cache, v, out_dim=out_dim, **kw)            # (rows_pde+bc, 1)
        if cache['n_ic']>0 and self.ic_weight!=0.0:
            j_ic = -self.ic_weight * self.Kern._get('analytic_jvp_from_cache')(cache['model_cache_ic'], v, out_dim)
            if j_ic.dim() == 1: j_ic = j_ic.unsqueeze(1)
            return torch.cat([j, j_ic], dim=0)                      # (rows_pde+bc+ic, 1)
        return j

    def diag(self, cache, out_dim=None, **kw):
        d = super().diag(cache, out_dim=out_dim, **kw)
        if cache['n_ic']>0 and self.ic_weight!=0.0:
            d = d + (self.ic_weight**2) * self.Kern._get('analytic_Hessian_diag_from_cache')(cache['model_cache_ic'], out_dim)
        return d

    def dense(self, cache, out_dim=None, **kw):
        H = super().dense(cache, out_dim=out_dim, **kw)
        if cache['n_ic']>0 and self.ic_weight!=0.0:
            H = H + (self.ic_weight**2) * self.Kern._get('analytic_Hessian_from_cache')(cache['model_cache_ic'], out_dim)
        return H

class EulerLagrangePDESegmentedAdaptor(PDESegmentedAdaptor):
    """
    Euler-Lagrange PDE adaptor for energies L(x, u, g) with g = ∇u.
    (L must be C² in (u,g); explicit x supported via include_explicit_x.)

    Residual: r(x) = div_x(∂L/∂g) - ∂L/∂u, evaluated via chain-rule:
       r = (A · g) + (B : H) - L_u [+ dLgdx_explicit if include_explicit_x],
    where:
      - A[b,o,i]   = ∂(∂L/∂g_i)/∂u_o     (default: diagonal across outputs unless allow_output_coupling)
      - B[b,o,i,j] = ∂(∂L/∂g_i)/∂g_j
      - H[...,j,i] = ∂/∂x_i g[...,j]  (note index order)

    Requirements:
      * L must be C² in (u,g). Explicit x-dependence is supported (set include_explicit_x=True).
      * Kernel must expose grad and grad_grad paths; for Nx>1 & anisotropic B, provide a gg_vjp (or 2nd-order hook).

    Shapes:
      x: [B,Nx], u: [B,O], g: [B,O,Nx], H: [B,O,Nx,Nx].

    Notes:
      - structure ∈ {'general','dirichlet','diffusion'}
      - EL cache now includes flags:
            need_u / need_g     -> whether u/g blocks are actually required by coefficients
            B_iso_scalar        -> scalar α(x,u) when B = α I  (unlocks trace JVP in JVP)
      - Dirichlet short-circuits: residual / VJP / JVP use Laplacian trace fast-paths only.
    """
    def __init__(self, model, L_fn, n_collocation=2048, n_bc=0, bc_points=None,
                 pde_weight=1.0, bc_weight=0.0, bc_target=None, sampler=None,
                 dtype=torch.float64, include_explicit_x=False,
                 structure: str = 'general',                # NEW
                 alpha_fn=None, alpha_depends_on_u: bool=True   # NEW (for structure='diffusion')
                 ):
        super().__init__(model, n_collocation=n_collocation, n_bc=n_bc, bc_points=bc_points,
                         pde_weight=pde_weight, bc_weight=bc_weight, sampler=sampler, dtype=dtype)
        self._L_fn = L_fn
        self._bc_target_fn = bc_target
        self._include_explicit_x = bool(include_explicit_x)
        self._structure = (structure or 'general').lower()     # NEW
        self._alpha_fn = alpha_fn                               # NEW
        self._alpha_depends_on_u = bool(alpha_depends_on_u)     # NEW
        self._coef_dtype = dtype                                # NEW: ensure coefficients/tolerances in a stable dtype

    def bc_target(self, x_bc):
        return self._bc_target_fn(x_bc) if self._bc_target_fn else super().bc_target(x_bc)

    @torch.no_grad()
    def _u_g_H(self, x):
        u  = self.Kern.forward(x)                  # [B,O]
        g  = self.base_model.grad(x)               # [B,O,Nx]
        H  = self.base_model.grad_grad(x)          # [B,O,Nx,Nx] with H[..., j, i] = d/dx_i g[..., j]
        return u, g, H

    def _z(self, t, like): return torch.zeros_like(like) if t is None else t
    def _ensure_req(self, t, ref): return t + (0.0 * ref) if (t is not None and not t.requires_grad) else t

    # ======================= COEFFICIENTS BUILDER ===========================
    # Reuses coefficients only if they were built for this exact x buffer.
    def _coeffs(self, x, mc):
        if mc.get('EL', {}).get('x_id') == x.data_ptr():
            return

        B_, O, Nx = x.shape[0], self._nout(), self._Nx()
        dev, dt = x.device, self._coef_dtype

        # ------------------------ FAST-PATH: Dirichlet -----------------------
        # L = 1/2 ||g||^2  ->  A=0, B=I, L_u=0; r = tr(H).
        if self._structure == 'dirichlet':
            I = torch.eye(Nx, device=dev, dtype=dt).view(1, 1, Nx, Nx).expand(B_, O, Nx, Nx).contiguous()
            E = {
                'A': torch.zeros(B_, O, Nx, device=dev, dtype=dt),
                'B': I,
                'Lu': torch.zeros(B_, O, device=dev, dtype=dt),
                'coef_du': torch.zeros(B_, O, device=dev, dtype=dt),
                'coef_dg': torch.zeros(B_, O, Nx, device=dev, dtype=dt),
                'g': torch.empty(0, device=dev, dtype=dt),   # not needed downstream
                'H': torch.empty(0, device=dev, dtype=dt),   # not needed for residual (trace used)
                'need_u': False, 'need_g': False,            # NEW: skip u/g blocks in VJP/JVP
                'B_iso_scalar': torch.ones(B_, O, device=dev, dtype=dt)  # NEW: B = 1·I
            }
            mc['EL'] = E; mc['EL']['x_id'] = x.data_ptr()
            return

        # ------------------------ FAST-PATH: Diffusion -----------------------
        # L(x,u,g) = 1/2 α(x,u) ||g||^2   ⇒ B = α I,  A = α_u g,  L_u = 1/2 α_u ||g||²
        if self._structure == 'diffusion':
            assert callable(self._alpha_fn), "alpha_fn must be provided for structure='diffusion'"

            with torch.enable_grad():
                xD = x.detach().requires_grad_(self._include_explicit_x)
                u_var = self.Kern.forward(xD).detach().requires_grad_(self._alpha_depends_on_u)  # treat u only for α(u)
                alpha = self._alpha_fn(xD, u_var)                                                # [B,O] or [B,1]→broadcast
                if alpha.ndim == 1: alpha = alpha.view(-1, 1).expand(B_, O)
                alpha = alpha.to(dt)

                if self._alpha_depends_on_u:
                    a_u  = torch.autograd.grad(alpha.sum(), u_var, create_graph=False,
                                              retain_graph=self._include_explicit_x)[0].to(dt)  # [B,O]
                    # a_uu is cheap and needed for coef_du
                    a_uu = torch.autograd.grad(a_u.sum(), u_var, create_graph=False,
                                               retain_graph=self._include_explicit_x)[0].to(dt)  # [B,O]
                else:
                    a_u  = torch.zeros(B_, O, device=dev, dtype=dt)
                    a_uu = torch.zeros(B_, O, device=dev, dtype=dt)

                if self._include_explicit_x:
                    a_x = torch.autograd.grad(alpha.sum(), xD, create_graph=False, retain_graph=False)[0].to(dt)  # [B,Nx]
                else:
                    a_x = None

            with torch.no_grad():
                g   = self.Kern.grad(x).to(dt)                                   # [B,O,Nx]
                g2  = g.pow(2).sum(-1)                                           # [B,O]
                trH = self.Kern.grad_grad_trace_from_cache(mc, out_dim=None).to(dt)  # [B,O]

            I = torch.eye(Nx, device=dev, dtype=dt).view(1, 1, Nx, Nx)
            Bmat    = (alpha[..., None, None] * I).expand(B_, O, Nx, Nx).contiguous()  # ∂Lg/∂g = α I
            A       = a_u[..., None] * g                                              # ∂Lg/∂u = α_u g
            Lu      = 0.5 * a_u * g2                                                  # ∂L/∂u

            # Coefficients for JVP/Jᵀ·w (excluding explicit x-term by design)
            coef_du = (a_u * trH) + (0.5 * a_uu * g2)                                 # ∂/∂u [α·trH + 1/2 α_u ||g||²]
            coef_dg = a_u[..., None] * g                                              # ∂/∂g [1/2 α_u ||g||²] = α_u g

            # Flags to avoid unnecessary blocks
            tol = 0.0
            need_u = bool((coef_du.abs().max() > tol).item())
            need_g = bool((coef_dg.abs().max() > tol).item())

            E = {'A': A, 'B': Bmat, 'Lu': Lu, 'coef_du': coef_du, 'coef_dg': coef_dg,
                 'g': g, 'H': torch.empty(0, device=dev, dtype=dt),
                 'alpha': alpha, 'alpha_u': a_u, 'trH': trH,
                 'need_u': need_u, 'need_g': need_g,
                 'B_iso_scalar': alpha}                                              # NEW: isotropic scalar field
            if a_x is not None:
                # explicit x-term (u,g held fixed): (∇_x α)·g
                E['dLgdx_explicit'] = (a_x.unsqueeze(1) * g).sum(-1)  # [B,O]

            # Detach everything we cache (keep it lean)
            for k in list(E.keys()):
                if isinstance(E[k], torch.Tensor): E[k] = E[k].detach()

            mc['EL'] = E; mc['EL']['x_id'] = x.data_ptr()
            return

        # -------------------------- GENERAL PATH -----------------------------
        # This is your original, explicit-AD implementation (kept for general L).
        u, g, H = self._u_g_H(x)                   # [B,O], [B,O,Nx], [B,O,Nx,Nx]
        B_, O, Nx = u.shape[0], u.shape[1], g.shape[2]
        dev, dt = u.device, u.dtype

        with torch.enable_grad():
            xD = x.detach()
            uT = u.detach().requires_grad_(True)        # [B,O]
            gT = g.detach().requires_grad_(True)        # [B,O,Nx]

            L  = self._L_fn(xD, uT, gT)                 # [B]—broadcast ok
            Lu = self._z(torch.autograd.grad(L.sum(), uT, create_graph=True, retain_graph=True, allow_unused=True)[0], uT)  # [B,O]
            Lg = self._z(torch.autograd.grad(L.sum(), gT, create_graph=True, retain_graph=True, allow_unused=True)[0], gT)  # [B,O,Nx]

            Lu = self._ensure_req(Lu, uT) # we make sure we can differentiate Lu again even if it's identically zero

            # A[i] = d(Lg[...,i])/du_k (diagonal in outputs under decoupling)
            A  = torch.empty(B_, O, Nx, device=dev, dtype=dt)
            # B[i,j] = d(Lg[...,i])/dg_{:,j}
            Bc = torch.empty(B_, O, Nx, Nx, device=dev, dtype=dt)

            # Derivatives needed for coefficients
            Au = torch.empty(B_, O, Nx, device=dev, dtype=dt)
            Ag = torch.empty(B_, O, Nx, Nx, device=dev, dtype=dt)
            Bu = torch.empty(B_, O, Nx, Nx, device=dev, dtype=dt)
            Bg = torch.empty(B_, O, Nx, Nx, Nx, device=dev, dtype=dt)

            # --- loop over spatial i (and j inside for Bg/Bu) ---
            for i in range(Nx):
                s_i = Lg[..., i].sum()  # scalar
                Ai_full = torch.autograd.grad(s_i, uT, create_graph=True, retain_graph=True, allow_unused=True)[0]
                Bi_full = torch.autograd.grad(s_i, gT, create_graph=True, retain_graph=True, allow_unused=True)[0]
                Ai_full = self._z(Ai_full, uT); Bi_full = self._z(Bi_full, gT)
                Ai_full = self._ensure_req(Ai_full, uT); Bi_full = self._ensure_req(Bi_full, gT)

                # decoupled outputs: take the diagonal per output (here we keep full per-output rows as in your impl)
                A[:, :, i]     = Ai_full
                Bc[:, :, i, :] = Bi_full  # already [B,O,Nx]; j-dim is the last

                # Au_i = dA_i/du ; Ag_i = dA_i/dg
                sA_i = A[:, :, i].sum()
                Au_i = torch.autograd.grad(sA_i, uT, retain_graph=True, allow_unused=True)[0]
                Ag_i = torch.autograd.grad(sA_i, gT, retain_graph=True, allow_unused=True)[0]
                Au[:, :, i]     = self._z(Au_i, uT)
                Ag[:, :, i, :]  = self._z(Ag_i, gT)

                # For B: need per-(i,j) derivatives to keep the j index for contraction with H[..., j, i]
                for j in range(Nx):
                    sB_ij = Bc[:, :, i, j].sum()
                    Bu_ij = torch.autograd.grad(sB_ij, uT, retain_graph=True, allow_unused=True)[0]
                    Bg_ij = torch.autograd.grad(sB_ij, gT, retain_graph=True, allow_unused=True)[0]
                    Bu[:, :, i, j]     = self._z(Bu_ij, uT)
                    Bg[:, :, i, j, :]  = self._z(Bg_ij, gT)

            # Second partials of L_u
            C = self._z(torch.autograd.grad(Lu.sum(), uT, retain_graph=True, allow_unused=True)[0], uT)       # [B,O]
            D = self._z(torch.autograd.grad(Lu.sum(), gT, retain_graph=True, allow_unused=True)[0], gT)       # [B,O,Nx]

        # Coefficients
        # coef_du: [B,O] = sum_i Au_i*g_i + sum_{i,j} Bu_ij*H_{j,i} - C
        coef_du = (Au * g).sum(-1) + torch.einsum('boij,boji->bo', Bu, H) - C

        # coef_dg[m]: [B,O,Nx] = A_m + sum_i Ag_{i,m}*g_i + sum_{i,j} Bg_{i,j,m}*H_{j,i} - D_m
        coef_dg = A + torch.einsum('boim,boi->bom', Ag, g) + torch.einsum('boijm,boji->bom', Bg, H) - D

        # Flags (avoid unnecessary u/g blocks if coeffs are zero)
        tol = 0.0
        need_u = bool((coef_du.abs().max() > tol).item())
        need_g = bool((coef_dg.abs().max() > tol).item())

        B_iso_scalar = None
        diag_B = Bc.diagonal(dim1=-2, dim2=-1)
        off_B = Bc - torch.diag_embed(diag_B)
        if torch.allclose(off_B, off_B * 0, atol=1e-12, rtol=0.0):
            alpha_B = diag_B.mean(dim=-1)
            if torch.allclose(diag_B, alpha_B.unsqueeze(-1), atol=1e-12, rtol=0.0):
                B_iso_scalar = alpha_B

        mc['EL'] = {'A': A, 'B': Bc, 'Lu': Lu, 'g': g, 'H': H,
                    'coef_du': coef_du, 'coef_dg': coef_dg,
                    'need_u': need_u, 'need_g': need_g,
                    'B_iso_scalar': B_iso_scalar}
        mc['EL']['x_id'] = x.data_ptr()

        # Optional explicit x-term: sum_i ∂(Lg_{:,i})/∂x_i with (u,g) detached (does not affect JVP/VJP)
        if self._include_explicit_x:
            with torch.enable_grad():
                xreq  = x.detach().requires_grad_(True)
                u_fix = u.detach()                               # hold u fixed for this term
                g_var = g.detach().requires_grad_(True)          # treat g as an independent variable

                # L may depend on x explicitly; we want ∑_i ∂/∂x_i ( ∂L/∂g_i ) with u,g fixed.
                Lx    = self._L_fn(xreq, u_fix, g_var)
                Lg_x  = torch.autograd.grad(Lx.sum(), g_var, create_graph=True)[0]   # [B,O,Nx]

                dLgdx_exp = []
                for i in range(Nx):
                    # ∂/∂x_i of (∂L/∂g_i) with u,g fixed (xreq provides the x dependence)
                    dLgdx_i = torch.autograd.grad(Lg_x[..., i].sum(), xreq, retain_graph=True)[0]
                    dLgdx_exp.append(dLgdx_i[..., i])  # take the i-th component
                mc['EL']['dLgdx_explicit'] = torch.stack(dLgdx_exp, dim=-1).sum(-1)  # [B,O]

        # Detach EL cache tensors so we don't hold graphs
        for k in ('A','B','Lu','g','H','coef_du','coef_dg','dLgdx_explicit'):
            if k in mc['EL'] and isinstance(mc['EL'][k], torch.Tensor):
                mc['EL'][k] = mc['EL'][k].detach()

    # ---------- Residual: A·g + B:H - L_u (+ explicit x if requested) ----------
    def pde_residual(self, x, mc):
        # NEW: Dirichlet short-circuit → r = tr(H) (no EL coeffs required)
        if getattr(self, "_structure", "") == "dirichlet":
            try:
                return self.Kern.grad_grad_trace_from_cache(mc, out_dim=None)   # [B,O]
            except Exception:
                # Fallback: compute Hessian and take trace
                H = self.base_model.grad_grad(x)
                return H.diagonal(0, -2, -1).sum(-1)

        self._coeffs(x, mc)
        E = mc['EL']
        r = (E['A'] * E['g']).sum(-1) + torch.einsum('boij,boji->bo', E['B'], E['H']) - E['Lu']
        if 'dLgdx_explicit' in E: r = r + E['dLgdx_explicit']
        return r

    def _vjp_H_block(self, mc, E, w, out_dim):
        Nx = self._Nx()

        # NEW: if B is isotropic (α I), use trace VJP directly when available
        alpha = E.get('B_iso_scalar', None)
        if alpha is not None:
            # contraction (B:H) under VJP with weight w is α * tr_vjp
            tr_vjp = self.Kern.tr_vjp(mc, w * alpha, out_dim)   # [P] or [1,P]
            return tr_vjp

        # weight tensor for H_{j,i} (note transpose to match contraction)
        WH = (E['B'].transpose(-1, -2)) * w.unsqueeze(-1).unsqueeze(-1)  # [B,O,Nx,Nx]

        # 1) Best: explicit full Hessian VJP
        if hasattr(self.Kern, 'gg_vjp'):
            return self.Kern.gg_vjp(mc, WH, out_dim)

        # 2) Generic 2nd-order VJP hook if exposed by the kernel view
        try:
            fn = self.Kern._get('grad_grad_analytic_vjp_from_cache')
            return fn(mc, WH, out_dim)
        except Exception:
            pass

        # 3) Trace-only fallback (exact only for Nx==1 or isotropic B ∝ I)
        if not hasattr(self.Kern, 'tr_vjp'):
            raise RuntimeError("EL vjp: need gg_vjp, grad_grad_analytic_vjp_from_cache, or tr_vjp for the Hessian path.")

        if Nx == 1:
            w_eff = (E['B'][..., 0, 0] * w)      # [B,O]
            return self.Kern.tr_vjp(mc, w_eff, out_dim)

        # Nx>1: exact only if B is (approximately) scalar×I
        B = E['B']
        diag = B.diagonal(dim1=-2, dim2=-1)     # [B,O,Nx]
        off  = B - torch.diag_embed(diag)       # [B,O,Nx,Nx]
        if torch.allclose(off, off*0, atol=1e-12, rtol=0.0):   # isotropic within tolerance
            alpha = diag.mean(-1)               # [B,O]
            return self.Kern.tr_vjp(mc, alpha * w, out_dim)

        raise RuntimeError(
            "EL vjp: only Laplacian trace available but B has off-diagonals for Nx>1; "
            "please implement gg_vjp or grad_grad_analytic_vjp_from_cache for exact EL."
        )

    # ---------- VJP: parameters ← rows ----------
    def vjp(self, cache, v, out_dim=None):
        Bp, Op, n_pde, Bb, Ob, n_bc = self._pde_bc_counts(cache)
        mc = cache['model_cache_pde']; flat = v.reshape(-1)
        if n_pde and n_bc and flat.numel()==n_pde+n_bc:
            w_pde = flat[:n_pde].view(Bp, Op); w_bc = flat[n_pde:].view(Bb, Ob)
        elif flat.numel()==n_pde:
            w_pde = flat.view(Bp, Op); w_bc = None
        elif n_bc and flat.numel()==n_bc:
            w_pde = None; w_bc = flat.view(Bb, Ob)
        else:
            raise RuntimeError("bad v length in EL vjp")

        gtot = 0

        # Dirichlet: ONLY trace VJP for PDE block
        if getattr(self, "_structure", "") == "dirichlet":
            if w_pde is not None:
                gtot = gtot + self.pde_weight * self.Kern.tr_vjp(mc, w_pde, out_dim)
            if w_bc is not None:
                fn = getattr(self.Kern.base,'analytic_vjp_from_cache',None) or getattr(self.Kern.target,'vjp')
                gtot = gtot - self.bc_weight * fn(cache['model_cache_bc'], w_bc, out_dim)
            return gtot

        # General / Diffusion
        self._coeffs(cache['x'], mc)
        E = mc['EL']

        if w_pde is not None:
            w = w_pde
            vjp_u = vjp_g = 0
            if E.get('need_u', True):
                wu    = E['coef_du'] * w                      # [B,O]
                vjp_u = self.Kern._get('analytic_vjp_from_cache')(mc, wu, out_dim)
            if E.get('need_g', True):
                wg    = E['coef_dg'] * w.unsqueeze(-1)        # [B,O,Nx]
                vjp_g = self.Kern._get('grad_analytic_vjp_from_cache')(mc, wg, out_dim)
            vjp_H = self._vjp_H_block(mc, E, w, out_dim)
            gtot = gtot + self.pde_weight * (vjp_u + vjp_g + vjp_H)

        if w_bc is not None:
            fn = getattr(self.Kern.base,'analytic_vjp_from_cache',None) or getattr(self.Kern.target,'vjp')
            gtot = gtot - self.bc_weight * fn(cache['model_cache_bc'], w_bc, out_dim)
        return gtot

    # ---------- JVP: rows → parameters ----------
    def jvp(self, cache, v, out_dim=None):
        # NEW: Dirichlet → reuse PDESegmentedAdaptor Laplacian fast-path (trace JVP) + BC
        if getattr(self, "_structure", "") == "dirichlet":
            return super().jvp(cache, v, out_dim)

        mc = cache['model_cache_pde']; E = mc['EL']
        Bp, Op, n_pde, Bb, Ob, n_bc = self._pde_bc_counts(cache)
        Nx = self._Nx()

        # how many RHS columns are we asked to process?
        ny = int(v.shape[1]) if (isinstance(v, torch.Tensor) and v.ndim == 2) else 1

        # pull JVPs from the kernel, but skip u/g blocks if not needed
        du = dg = None
        if E.get('need_u', True):
            du = self.Kern._get('analytic_jvp_from_cache')(mc, v, out_dim)      # [B,O] | [B,O,ny] | [n_pde,(1|ny)] | [B,ny] (O=1)
        if E.get('need_g', True):
            dg = self.Kern._get('grad_analytic_jvp_from_cache')(mc, v, out_dim) # [B,O,Nx] | [B,O,Nx,ny] | [B,Nx] | [n_pde,(1|ny)]

        # H-block: if B is isotropic (α I), use cheaper trace-JVP; else full gg_jvp
        use_trace = False
        trJ = None
        alpha_iso = E.get('B_iso_scalar', None)
        if alpha_iso is not None:
            try:
                trJ = self.Kern.tr_jvp(mc, v, out_dim)                          # [B,1] or [B] or [n_pde,(1|ny)]
                use_trace = True
            except Exception:
                use_trace = False

        if use_trace:
            dH = trJ   # will be scaled by α later when forming term_H
        else:
            if hasattr(self.Kern, 'gg_jvp'):
                dH = self.Kern.gg_jvp(mc, v, out_dim)                           # [B,O,Nx,Nx] | [B,O,Nx,Nx,ny] | [n_pde,(1|ny)]
            else:
                dH = self.Kern._get('grad_grad_analytic_jvp_from_cache')(mc, v, out_dim)

        # ---- canonicalize du → [B,O,ny] ----
        if du is None:
            # allocate a cheap zero tensor with the right shape if we skipped u
            du = cache['y'].new_zeros(Bp, Op, ny)
        else:
            if du.ndim == 1 and du.numel() == n_pde:
                du = du.view(Bp, Op, 1)
            elif du.ndim == 2:
                if du.shape == (n_pde, ny):       du = du.view(Bp, Op, ny)
                elif du.shape == (n_pde, 1):      du = du.view(Bp, Op, 1)
                elif du.shape == (Bp, Op):        du = du.unsqueeze(-1).expand(Bp, Op, ny)
                elif du.shape == (Bp, ny) and Op == 1:
                    du = du.view(Bp, 1, ny)
                else:
                    raise RuntimeError(f"Unexpected du shape {tuple(du.shape)}")
            elif du.ndim == 3:
                if du.shape[-1] == 1 and ny > 1:  du = du.expand(Bp, Op, ny)
                elif du.shape[-1] != ny:
                    raise RuntimeError(f"du RHS columns mismatch: got {du.shape[-1]} need {ny}")
            else:
                raise RuntimeError(f"Unexpected du ndim {du.ndim}")

        # ---- canonicalize dg → [B,O,Nx,ny] ----
        if dg is None:
            dg = cache['y'].new_zeros(Bp, Op, Nx, ny)
        else:
            if dg.ndim == 1 and dg.numel() == n_pde:
                dg = dg.view(Bp, Op, 1, 1)
            elif dg.ndim == 2:
                if dg.shape == (n_pde, ny):       dg = dg.view(Bp, Op, 1, ny)  # Nx==1 case
                elif dg.shape == (n_pde, 1):      dg = dg.view(Bp, Op, 1, 1)
                elif dg.shape == (Bp, Nx) and Op == 1:
                    dg = dg.view(Bp, 1, Nx, 1).expand(Bp, Op, Nx, ny)
                elif dg.shape == (Bp, Op):
                    dg = dg.view(Bp, Op, 1, 1).expand(Bp, Op, 1, ny)
                elif dg.shape == (Bp, ny) and Op == 1:
                    dg = dg.view(Bp, 1, 1, ny).expand(Bp, Op, 1, ny)
                else:
                    raise RuntimeError(f"Unexpected dg shape {tuple(dg.shape)}")
            elif dg.ndim == 3:
                if dg.shape == (Bp, Op, Nx):      dg = dg.unsqueeze(-1).expand(Bp, Op, Nx, ny)
                elif dg.shape == (Bp, Nx, ny) and Op == 1:
                    dg = dg.view(Bp, 1, Nx, ny).expand(Bp, Op, Nx, ny)
                elif dg.shape == (Bp, Op, ny):    dg = dg.view(Bp, Op, 1, ny)
                else:
                    raise RuntimeError(f"Unexpected dg shape {tuple(dg.shape)}")
            elif dg.ndim == 4:
                if dg.shape[-1] == 1 and ny > 1:  dg = dg.expand(Bp, Op, Nx, ny)
                elif dg.shape[-1] != ny:
                    raise RuntimeError(f"dg RHS columns mismatch: got {dg.shape[-1]} need {ny}")
            else:
                raise RuntimeError(f"Unexpected dg ndim {dg.ndim}")

        # ---- canonicalize dH (or trace JVP) ----
        if use_trace:
            # trJ can be shaped [n_pde,(1|ny)] or [B,O,(1|ny)] or [B,(1|ny)]
            if isinstance(dH, torch.Tensor) and dH.ndim == 1 and dH.numel() == n_pde:
                dH = dH.view(Bp, Op, 1)          # [B,O,1]
            elif dH.ndim == 2 and dH.shape == (n_pde, ny):
                dH = dH.view(Bp, Op, ny)         # [B,O,ny]
            elif dH.ndim == 2 and dH.shape == (n_pde, 1):
                dH = dH.view(Bp, Op, 1)
            elif dH.ndim == 2 and dH.shape == (Bp, ny) and Op == 1:
                dH = dH.view(Bp, 1, ny)
            elif dH.ndim == 1 and dH.shape[0] == Bp and Op == 1:
                dH = dH.view(Bp, 1, 1)
            elif dH.ndim == 3 and dH.shape == (Bp, Op, ny):
                pass
            elif dH.ndim == 2 and dH.shape == (Bp, Op):
                dH = dH.unsqueeze(-1)
            else:
                # last resort: expand scalars
                dH = dH.reshape(Bp, Op, 1)
        else:
            # Full Hessian JVP: canonicalize to [B,O,Nx,Nx,ny]
            if dH.ndim == 1 and dH.numel() == n_pde:
                dH = dH.view(Bp, Op, 1, 1, 1)

            elif dH.ndim == 2:
                if dH.shape == (n_pde, ny):
                    dH = dH.view(Bp, Op, 1, 1, ny)
                elif dH.shape == (n_pde, 1):
                    dH = dH.view(Bp, Op, 1, 1, 1)
                elif dH.shape == (Bp, Op):
                    dH = dH.view(Bp, Op, 1, 1, 1)
                elif dH.shape == (Bp, Nx) and Op == 1:  # diagonal-only Hessian → embed on the diagonal
                    tmp = torch.zeros(Bp, Op, Nx, Nx, 1, device=dH.device, dtype=dH.dtype)
                    idx = torch.arange(Nx, device=dH.device)
                    tmp[:, :, idx, idx, 0] = dH.view(Bp, 1, Nx)
                    dH = tmp
                else:
                    raise RuntimeError(f"Unexpected dH shape {tuple(dH.shape)}")

            elif dH.ndim == 3:
                if dH.shape == (Bp, Op, 1):
                    dH = dH.view(Bp, Op, 1, 1, 1)
                elif dH.shape == (Bp, Op, ny):
                    dH = dH.view(Bp, Op, 1, 1, ny)
                elif dH.shape == (Bp, Nx, Nx) and Op == 1:
                    dH = dH.view(Bp, 1, Nx, Nx, 1)
                    if ny > 1:
                        dH = dH.expand(Bp, 1, Nx, Nx, ny)
                else:
                    raise RuntimeError(f"Unexpected dH shape {tuple(dH.shape)}")

            elif dH.ndim == 4:
                if dH.shape == (Bp, Nx, Nx, ny) and Op == 1:
                    dH = dH.view(Bp, 1, Nx, Nx, ny)
                elif dH.shape == (Bp, Nx, Nx, 1) and Op == 1:
                    dH = dH.view(Bp, 1, Nx, Nx, 1)
                else:
                    # assume [Bp, Op, Nx, Nx] → add RHS axis
                    dH = dH.unsqueeze(-1)                            # [Bp, Op, Nx, Nx, 1]
                    if ny > 1:
                        dH = dH.expand(Bp, Op, Nx, Nx, ny)

            elif dH.ndim == 5:
                if dH.shape[-1] == 1 and ny > 1:
                    dH = dH.expand(Bp, Op, Nx, Nx, ny)
                elif dH.shape[-1] != ny:
                    raise RuntimeError(f"dH RHS columns mismatch: got {dH.shape[-1]} need {ny}")
            else:
                raise RuntimeError(f"Unexpected dH ndim {dH.ndim}")

        # ---- contract to [B,O,ny] and flatten to [n_rows, ny] ----
        # term_du/term_dg may be zeros if we skipped u/g
        term_du = E['coef_du'][..., None] * du                                   # [B,O,ny]
        term_dg = (E['coef_dg'][..., None] * dg).sum(dim=-2)                     # sum over Nx → [B,O,ny]

        if use_trace:
            # term_H = α * trJ
            alpha = alpha_iso
            if alpha.ndim == 1: alpha = alpha.view(Bp, 1).expand(Bp, Op)
            if trJ.ndim == 2 and trJ.shape == (Bp, ny):
                trJ_eff = trJ.view(Bp, 1, ny).expand(Bp, Op, ny)
            elif trJ.ndim == 3 and trJ.shape == (Bp, Op, ny):
                trJ_eff = trJ
            elif trJ.ndim == 2 and trJ.shape == (Bp, 1):
                trJ_eff = trJ.expand(Bp, Op, 1)
            else:
                trJ_eff = trJ.view(Bp, Op, -1)
            term_H  = alpha[..., None] * trJ_eff                                   # [B,O,ny]
        else:
            term_H  = (E['B'][..., None] * dH.transpose(-2, -3)).sum(dim=(-3, -2)) # [B,O,ny]

        j_pde   = term_du + term_dg + term_H                                       # [B,O,ny]
        j       = (self.pde_weight * j_pde).reshape(Bp*Op, ny)                     # [n_pde, ny]

        # ---- BC block: take your existing path ----
        mc_bc = cache.get('model_cache_bc', None)
        if mc_bc is not None and self.bc_weight != 0.0 and mc_bc['f'].numel() > 0:
            fn   = getattr(self.Kern.base,'analytic_jvp_from_cache',None) or getattr(self.Kern.target,'jvp')
            j_bc = fn(mc_bc, v, out_dim)
            if j_bc.ndim == 3:                         j_bc = j_bc.reshape(Bb*Ob, j_bc.shape[-1])  # [Bb,Ob,ny] → [n_bc,ny]
            elif j_bc.ndim == 2 and j_bc.shape == (Bb, Ob): j_bc = j_bc.reshape(Bb*Ob, 1)
            elif j_bc.ndim == 1 and j_bc.numel() == Bb*Ob:   j_bc = j_bc.view(Bb*Ob, 1)
            elif j_bc.ndim == 2 and j_bc.shape == (Bb*Ob, 1): pass
            else: j_bc = j_bc.reshape(Bb*Ob, -1)

            if j_bc.shape[1] == 1 and ny > 1: j_bc = j_bc.expand(Bb*Ob, ny)
            elif j_bc.shape[1] != ny:
                raise RuntimeError(f"BC JVP column mismatch: expected {ny}, got {j_bc.shape[1]}")

            j = torch.cat([j, -self.bc_weight * j_bc], dim=0)                     # [n_pde+n_bc, ny]

        return j

    @staticmethod
    def _canon_value_rows(J, B, O):
        if J.ndim == 2 and J.shape[0] == B:
            return J.unsqueeze(1)
        if J.ndim == 3 and J.shape[:2] == (B, O):
            return J
        raise RuntimeError(f"Unexpected value-row Jacobian shape {tuple(J.shape)} for B={B}, O={O}.")

    @staticmethod
    def _canon_grad_rows(J, B, O, Nx):
        if J.ndim == 3 and J.shape[:2] == (B, Nx):
            return J.unsqueeze(1)
        if J.ndim == 4 and J.shape[:3] == (B, O, Nx):
            return J
        raise RuntimeError(f"Unexpected gradient-row Jacobian shape {tuple(J.shape)} for B={B}, O={O}, Nx={Nx}.")

    def _find_kernel_hook(self, name):
        for obj in (getattr(self.Kern, 'target', None), getattr(self.Kern, 'base', None)):
            fn = getattr(obj, name, None)
            if callable(fn):
                return fn
        return None

    def _projected_trace_rows(self, mc, alpha, *, out_dim=None):
        proj_fn = self._find_kernel_hook('_projected_trace_row_jacobian_from_cache')
        if proj_fn is None:
            raise NotImplementedError("Projected-trace row Jacobian hook is unavailable for this Euler-Lagrange kernel.")

        Nx = self._Nx()
        eye = torch.eye(Nx, device=alpha.device, dtype=alpha.dtype).view(1, 1, Nx, Nx)
        proj = alpha[..., None, None] * eye
        mc_proj = dict(mc)
        mc_proj['trace_projection'] = proj
        return proj_fn(mc_proj, out_dim=out_dim)

    def _exact_row_jacobian(self, cache, out_dim=None):
        if getattr(self, "_structure", "") == "dirichlet":
            raise NotImplementedError("Dirichlet uses the base projected-trace dense/diag path directly.")

        mc = cache['model_cache_pde']
        self._coeffs(cache['x'], mc)
        E = mc['EL']

        alpha = E.get('B_iso_scalar', None)
        if alpha is None:
            raise NotImplementedError("Euler-Lagrange exact row assembly currently requires isotropic B = alpha I.")

        value_fn = self._find_kernel_hook('analytic_jacobian_from_cache')
        if value_fn is None:
            raise NotImplementedError("Kernel does not expose analytic_jacobian_from_cache for Euler-Lagrange row assembly.")

        Bp, Op, _, Bb, Ob, n_bc = self._pde_bc_counts(cache)
        Oproc = 1 if out_dim is not None else Op
        Nx = self._Nx()

        J_u = self._canon_value_rows(value_fn(mc, out_dim=out_dim), Bp, Oproc)
        rows = J_u.new_zeros(Bp, Oproc, J_u.shape[-1])

        if E.get('need_u', True):
            coef_du = E['coef_du']
            if out_dim is not None:
                o = int(out_dim)
                coef_du = coef_du[:, o:o + 1]
            rows = rows + coef_du[..., None] * J_u

        if E.get('need_g', True):
            grad_fn = self._find_kernel_hook('grad_analytic_jacobian_from_cache')
            if grad_fn is None:
                raise NotImplementedError("Kernel does not expose grad_analytic_jacobian_from_cache for Euler-Lagrange row assembly.")
            J_g = self._canon_grad_rows(grad_fn(mc, out_dim=out_dim), Bp, Oproc, Nx)
            coef_dg = E['coef_dg']
            if out_dim is not None:
                o = int(out_dim)
                coef_dg = coef_dg[:, o:o + 1]
            rows = rows + torch.einsum('boi,boip->bop', coef_dg, J_g)

        if out_dim is not None:
            o = int(out_dim)
            alpha = alpha[:, o:o + 1]
        J_trace = self._canon_value_rows(self._projected_trace_rows(mc, alpha, out_dim=out_dim), Bp, Oproc)
        rows = self.pde_weight * (rows + J_trace).reshape(Bp * Oproc, -1)

        mc_bc = cache.get('model_cache_bc', None)
        if mc_bc is not None and self.bc_weight != 0.0 and n_bc > 0:
            J_bc = self._canon_value_rows(value_fn(mc_bc, out_dim=out_dim), Bb, Oproc if out_dim is not None else Ob)
            rows = torch.cat([rows, -self.bc_weight * J_bc.reshape(-1, J_bc.shape[-1])], dim=0)

        return rows.contiguous()

    def diag(self, cache, out_dim=None, **kw):
        if getattr(self, "_structure", "") == "dirichlet":
            return super().diag(cache, out_dim=out_dim, **kw)
        try:
            rows = self._exact_row_jacobian(cache, out_dim=out_dim)
            return (rows * rows).sum(dim=0).contiguous()
        except NotImplementedError:
            if self._prefer_row_vjp_assembly(cache):
                return self._diag_by_rows_vjp(cache, out_dim=out_dim)
            return self._diag_by_jvp(cache, out_dim)

    def dense(self, cache, out_dim=None, **kw):
        if getattr(self, "_structure", "") == "dirichlet":
            return super().dense(cache, out_dim=out_dim, **kw)
        try:
            rows = self._exact_row_jacobian(cache, out_dim=out_dim)
            return rows.t().matmul(rows).contiguous()
        except NotImplementedError:
            if self._prefer_row_vjp_assembly(cache):
                return self._dense_by_rows_vjp(cache, out_dim=out_dim)
            return self._dense_by_jvp(cache, out_dim)

class FokkerPlanck1D_SegmentedAdaptor(PDESegmentedAdaptor):
    """
    1D time-dependent Fokker-Planck adaptor on top of a time-conditioned PDF model p(x,t).

    Modes
    -----
    - "advection":   p_t + μ p_x - (D/2) p_xx = 0
    - "ou":          p_t + μ (p + x p_x) - (D/2) p_xx = 0
    - "custom":      p_t + ∂_x(b p) - (1/2) ∂^2_x(D p) = 0,
                      with drift b(x,t) and diffusion D(x,t) callables.
    """
    def __init__(self, kernel, *,
                 mu=0.0, D=1.0, mode="advection",
                 drift=None, diffusion=None,
                 x_bounds=None, t_ic=0.0, ic_sampler=None,
                 ic_weight=10.0, n_ic=256,
                 # initial condition options:
                 ic_fn=None,              # callable: x -> p0(x) [B,1]
                 ic_params=None,          # tuple: (x0, sigma) for Gaussian IC
                 **kwargs):
        super().__init__(kernel, **kwargs)
        self.mu, self.D   = float(mu), float(D)
        self.mode         = str(mode).lower()
        self.ic_weight    = float(ic_weight)
        self.n_ic         = int(n_ic)
        self._xic         = None

        self.drift_fn     = drift
        self.diffusion_fn = diffusion

        # store IC helpers
        self.x_bounds   = x_bounds           # e.g. (-3.0, 3.0)
        self.t_ic       = float(t_ic)
        self.ic_sampler = ic_sampler

        # IC config
        self.ic_fn     = ic_fn
        self.ic_params = ic_params  # expected (x0, sigma)

        if self.mode not in {"advection", "ou", "custom"}:  # (ou = Ornstein-Uhlenbeck)
            raise ValueError(f"Unknown FP mode: {mode}")

        if self.mode == "custom" and (self.drift_fn is None or self.diffusion_fn is None):
            raise ValueError("custom mode requires drift= and diffusion= callables")

    # ---- helpers --------------------------------------------------------------

    def _bm(self):
        return (getattr(self.Kern, 'target', None)
             or getattr(self.Kern, 'base',   None)
             or getattr(self,     'base_model', None)
             or getattr(self,     'model', None))

    def _split_xt(self, X, bm):
        Nx = int(getattr(bm, 'Nx_size', 1))
        x = X[:, :Nx]
        t = X[:, Nx:Nx+1]
        return x, t

    def _forward_p(self, x, t, bm):
        # always call the base correctly for time-conditioned models
        return bm(x, t) if bool(getattr(bm, 'time_conditioned', False)) else bm(x)

    def _derivs(self, x, t, bm, mc=None):
        # Prefer cached derivatives (same source as VJP/JVP) if present
        if mc is not None and all(k in mc and mc[k] is not None
                                for k in ('df_dx','d2f_dx2','df_dt')):
            pt = mc['df_dt']
            px = mc['df_dx']
            pxx = mc['d2f_dx2']

            if pt.ndim == 2:
                pt = pt[:, 0:1]
            elif pt.ndim == 1:
                pt = pt.view(-1, 1)
            else:
                pt = pt.reshape(pt.shape[0], -1)[:, 0:1]

            if px.ndim == 3:
                px = px[:, 0, :]
            elif px.ndim != 2:
                px = px.reshape(px.shape[0], -1)
            px = px[:, 0:1]

            if pxx.ndim == 4:
                pxx = pxx[:, 0, :, :]
            elif pxx.ndim == 3:
                pass
            else:
                pxx = pxx.reshape(pxx.shape[0], 1, 1)
            pxx = pxx[:, 0:1, 0:1].reshape(-1, 1)

            return pt, px, pxx
        # Fallback to analytic calls
        px  = bm.grad(x, t)          # (B,1,1)
        pxx = bm.grad_grad(x, t)     # (B,1,1,1)
        pt  = bm.tgrad(x, t)         # (B,1)
        return pt[:,0:1], px[:,0,0:1], pxx[:,0,0:1,0:1].reshape(-1, 1)

    # ---- IC target ------------------------------------------------------------

    def initial_condition(self, xic):
        """
        Returns p0(x) evaluated at x = xic[:,0].
        Priority: ic_fn(x) if provided, else Gaussian with ic_params=(x0, sigma).
        """
        x = xic[:, 0:1]

        # User-supplied callable wins
        if callable(self.ic_fn):
            return self.ic_fn(x)

        # Fallback: Gaussian with (x0, sigma)
        if self.ic_params is None:
            raise ValueError(
                "No initial condition specified: provide ic_fn= or ic_params=(x0, sigma)."
            )
        x0, sigma = self.ic_params
        x0   = x.new_tensor(float(x0))
        sigma= x.new_tensor(float(sigma))
        norm = 1.0 / (math.sqrt(2.0 * math.pi) * sigma)
        return norm * torch.exp(-0.5 * ((x - x0) / sigma) ** 2)

    # ---- cache building (fix BC forward for time) ----------------------------

    def _get_model_cache(self, X, segments=None, y=None, y_sigma=None):
        bm = self._bm()
        if bm is None:
            raise RuntimeError("Cannot locate base model for cache building.")
        dev = X.device if torch.is_tensor(X) else self._param_device()
        seg = self._segments_or_all(dev, segments)
        Nx  = int(getattr(bm, 'Nx_size', 1))
        O   = int(getattr(bm, 'Nout_size', 1))
        if X.ndim != 2:
            raise RuntimeError("Collocation array must be 2D: [B, Nx(+t)].")

        time_cond = bool(getattr(bm, 'time_conditioned', False))
        if time_cond:
            if X.size(1) < Nx + 1:
                raise RuntimeError("Expected [x(=Nx cols), t] for time-conditioned model.")
            x, t = self._split_xt(X, bm)
            B = x.size(0)
            if y is None:       y = torch.zeros(B, O, device=x.device, dtype=x.dtype)
            if y_sigma is None: y_sigma = torch.ones_like(y)
            try:
                mc = bm.build_cache((x, t, y, y_sigma), segments=seg)
            except TypeError:
                mc = bm.build_cache((x, t, y, y_sigma), seg)
            # Ensure Laplacian projection (identity) is present for trace paths
            if 'W' not in mc:
                I = torch.eye(Nx, device=x.device, dtype=x.dtype).view(1, 1, Nx, Nx)
                mc['W'] = I.expand(B, 1, Nx, Nx).contiguous()
            return mc
        else:
            x = X
            B = x.size(0)
            if y is None:       y = torch.zeros(B, O, device=x.device, dtype=x.dtype)
            if y_sigma is None: y_sigma = torch.ones_like(y)
            try:
                mc = bm.build_cache((x, y, y_sigma), segments=seg)
            except TypeError:
                mc = bm.build_cache((x, y, y_sigma), seg)
            # Ensure Laplacian projection (identity) is present for trace paths
            if 'W' not in mc:
                I = torch.eye(Nx, device=x.device, dtype=x.dtype).view(1, 1, Nx, Nx)
                mc['W'] = I.expand(B, 1, Nx, Nx).contiguous()
            return mc

    def build_cache(self, data=None, segments=None, **kw):
        base = super().build_cache(data, segments, **kw)

        # --- FIX BC forward for time-conditioned models ---
        mc_bc = base.get('model_cache_bc', None)
        if mc_bc is not None and self.bc_weight != 0.0 and mc_bc['f'].numel() > 0:
            bm = self._bm()
            xbc = base['xbc']
            if bool(getattr(bm, 'time_conditioned', False)) and xbc is not None and xbc.size(1) >= int(getattr(bm,'Nx_size',1))+1:
                x, t = self._split_xt(xbc, bm)
                ybc  = self.bc_target(xbc)
                u_bc = self._forward_p(x, t, bm)
                r_bc = ybc - u_bc
                # rebuild r in-place to ensure BC rows use correct u
                n_pde = base['n_pde']
                r_pde = (base['r'][:n_pde] / max(self.pde_weight, 1e-12))
                base['r'] = torch.cat([self.pde_weight*r_pde, self.bc_weight*r_bc.reshape(-1)], dim=0)
                base['n_bc'] = int(r_bc.numel())

        # --- IC tail (unchanged except forward respects time) ---
        if self.ic_weight > 0.0 and self._xic is not None:
            xic = self._xic
            bm  = self._bm()
            yic = self.initial_condition(xic)
            mc_ic = self._get_model_cache(xic, segments=segments, y=yic)
            x, t = xic[:, 0:1], xic[:, 1:2]
            u_ic = self._forward_p(x, t, bm)
            r_ic = yic - u_ic
            base['r'] = torch.cat([base['r'], self.ic_weight * r_ic.reshape(-1)], dim=0)
            base['model_cache_ic'] = mc_ic
            base['n_ic'] = int(r_ic.numel())
        else:
            base['n_ic'] = 0

        return base

    # ---- residual -------------------------------------------------------------

    def pde_residual(self, X, mc):
        bm = self._bm()
        if bm is None:
            raise RuntimeError("Could not resolve base model for PDE residuals.")
        Nx = int(getattr(bm, 'Nx_size', 1))
        if X.ndim != 2 or X.size(1) < Nx+1:
            raise RuntimeError("Expected X=[x,t] with Nx+1 columns for time-conditioned model.")

        x, t = self._split_xt(X, bm)
        dp_dt, dp_dx, d2p_dx2 = self._derivs(x, t, bm, mc)

        if self.mode == "advection":
            res = dp_dt + self.mu * dp_dx - 0.5 * self.D * d2p_dx2

        elif self.mode == "ou":
            p   = mc['f'] if 'f' in mc else self._forward_p(x, t, bm)
            res = dp_dt + self.mu*(p + x*dp_dx) - 0.5*self.D*d2p_dx2

        else:  # custom conservative form with drift=b(x,t), diffusion=D(x,t)
            x_req = x.detach().clone().requires_grad_(True)
            t_req = t.detach().clone().requires_grad_(True)

            b  = self.drift_fn(x_req, t_req)         # [B,1]
            Dv = self.diffusion_fn(x_req, t_req)     # [B,1]

            # b_x, D_x, D_xx via autograd over x (cheap; independent of θ)
            ones = torch.ones_like(b)
            (b_x,)  = torch.autograd.grad(b,  x_req, grad_outputs=ones, retain_graph=True, create_graph=False)
            (D_x,)  = torch.autograd.grad(Dv, x_req, grad_outputs=ones, retain_graph=True, create_graph=False)
            # D_xx: differentiate D_x w.r.t. x once more
            (D_xx,) = torch.autograd.grad(D_x, x_req, grad_outputs=torch.ones_like(D_x), retain_graph=False, create_graph=False)

            p = mc['f'] if 'f' in mc else self._forward_p(x, t, bm)
            res = dp_dt + b_x*p + b*dp_dx - 0.5*(D_xx*p + 2*D_x*dp_dx + Dv*d2p_dx2)

        return res.reshape(-1, 1)

    # ---- epoch prep (IC cloud) -----------------------------------------------

    def prepare_epoch(self, epoch: int, *, device):
        super().prepare_epoch(epoch, device=device)
        bm = self._bm()
        Nx = int(getattr(bm, 'Nx_size', 1))
        assert Nx == 1, "This adaptor is 1D in x."

        if callable(self.ic_sampler):
            Xi = self.ic_sampler(self.n_ic, Nx, device, self.dtype)  # [n,2] or [n,1]
            Xi = torch.as_tensor(Xi, device=device, dtype=self.dtype)
            if Xi.ndim == 1 or Xi.size(-1) == 1:
                x_pos  = Xi.reshape(-1)
                t_zero = torch.full_like(x_pos, self.t_ic)
                self._xic = torch.stack([x_pos, t_zero], dim=1)      # [n,2]
            else:
                # overwrite time column with t_ic
                Xi = Xi.clone()
                Xi[:, 1] = self.t_ic
                self._xic = Xi.contiguous()
            return

        # Otherwise, use supplied (x_min, x_max)
        if self.x_bounds is None:
            # last-resort: try to infer from boundary points if present
            bp = getattr(self, 'bc_points', None)
            if bp is not None:
                bp = torch.as_tensor(bp, device=device, dtype=self.dtype)
                x_min = float(bp[:, 0].min().item())
                x_max = float(bp[:, 0].max().item())
            else:
                raise ValueError("Provide x_bounds=(x_min,x_max) or ic_sampler=... for IC sampling.")
        else:
            x_min, x_max = map(float, self.x_bounds)

        x_pos  = torch.rand(self.n_ic, device=device, dtype=self.dtype) * (x_max - x_min) + x_min
        t_zero = torch.full_like(x_pos, self.t_ic)
        self._xic = torch.stack([x_pos, t_zero], dim=1)  # [n_ic, 2]

    def _pde_jvp_from_cache(self, cache, v, out_dim=None):
        mc = cache['model_cache_pde']
        X  = cache['x']
        bm = self._bm()
        Nx = int(getattr(bm, 'Nx_size', 1))
        assert Nx == 1, "FokkerPlanck1D expects Nx=1"

        get  = self.Kern._get
        # --- force scalar-returning paths ---
        j_dt = get('tgrad_analytic_jvp_from_cache')(mc, v, None)      # (B,1)
        j_dx = get('grad_analytic_jvp_from_cache')(mc, v, None)       # (B,1,1)
        # try:
        #     j_dxx = get('grad_grad_trace_analytic_jvp_from_cache')(mc, v, None)   # (B,1)
        # except Exception:
        #     Hjvp  = get('grad_grad_analytic_jvp_from_cache')(mc, v, None)         # (B,1,1,1)
        #     j_dxx = Hjvp[:, 0:1, 0:1, 0:1].reshape(-1, 1)
        Hjvp  = get('grad_grad_analytic_jvp_from_cache')(mc, v, None)  # (B,1,Nx,Nx)
        j_dxx = Hjvp[:, 0, 0, 0].reshape(-1, 1)

        if self.mode == "advection":
            g = j_dt + self.mu * j_dx.reshape(-1,1) - 0.5 * self.D * j_dxx
        elif self.mode == "ou":
            x = X[:, :Nx]
            j_f = get('analytic_jvp_from_cache')(mc, v, None)         # (B,1)
            g   = j_dt + self.mu * (j_f + x * j_dx.reshape(-1,1)) - 0.5 * self.D * j_dxx
        else:
            raise NotImplementedError("custom mode JVP not implemented for FP 1D here")
        return g   # (B,1)

    def _pde_vjp_from_cache(self, cache, w, out_dim=None):
        mc = cache['model_cache_pde']
        X  = cache['x']
        bm = self._bm()
        Nx = int(getattr(bm, 'Nx_size', 1))
        assert Nx == 1, "FokkerPlanck1D expects Nx=1"

        w1  = w.view(-1, 1)  # (B,1)
        get = self.Kern._get

        g   = get('tgrad_analytic_vjp_from_cache')(mc, w1, None)
        if self.mode == "advection":
            w_dx = w1.unsqueeze(-1)  # (B,1,1)
            g   += self.mu * get('grad_analytic_vjp_from_cache')(mc, w_dx, None)
        elif self.mode == "ou":
            x    = X[:, :Nx]
            w_dx = (x * w1).unsqueeze(-1)  # (B,1,1)
            g   += self.mu * (
                get('analytic_vjp_from_cache')(mc, w1, None) +
                get('grad_analytic_vjp_from_cache')(mc, w_dx, None)
            )
        else:
            raise NotImplementedError("custom mode VJP not implemented for FP 1D here")

        g   += (-0.5 * self.D) * get('grad_grad_trace_analytic_vjp_from_cache')(mc, w1, None)
        return g

    def vjp(self, cache, v, out_dim=None):
        """
        Accept either:
        • plain row weights (vector) for all rows [PDE | BC | IC], or
        • a PDE row-operator (flattened n_pde×n_pde) followed by BC and/or IC tails.
        """
        if v is None:
            P = int(self.num_parameters())
            return torch.zeros(1, P, device=cache['x'].device, dtype=cache['x'].dtype)

        # counts
        Bp, Op, n_pde, Bb, Ob, n_bc = self._pde_bc_counts(cache)
        n_ic = int(cache.get('n_ic', 0))
        cache['model_cache_pde']
        mc_bc  = cache.get('model_cache_bc', None)
        mc_ic  = cache.get('model_cache_ic', None)

        flat = v.reshape(-1)

        # Helper: apply PDE matrix block → row weights via r
        def _apply_pde_matrix_block(vec):
            M = vec.view(n_pde, n_pde)                # [n_pde, n_pde]
            r_full = cache['r'].reshape(-1)           # [n_pde (+ n_bc + n_ic)]
            r_pde  = r_full[:n_pde]                   # first n_pde entries
            return M @ r_pde                          # [n_pde]

        # ---------- MATRIX + TAIL(S) cases ----------
        if n_pde > 0:
            if flat.numel() == n_pde*n_pde:
                w_pde = _apply_pde_matrix_block(flat)
                g = self.pde_weight * self._pde_vjp_from_cache(cache, w_pde.view(Bp, Op), out_dim)
                return g

            if flat.numel() == n_pde*n_pde + n_bc:
                w_pde = _apply_pde_matrix_block(flat[: n_pde*n_pde])
                w_bc  = flat[n_pde*n_pde : ] if n_bc > 0 else None
                g = self.pde_weight * self._pde_vjp_from_cache(cache, w_pde.view(Bp, Op), out_dim)
                if w_bc is not None and n_bc > 0 and mc_bc is not None:
                    g_fn = (getattr(self.Kern.base,   'analytic_vjp_from_cache', None)
                        or getattr(self.Kern.target, 'vjp'))
                    g = g - self.bc_weight * g_fn(mc_bc, w_bc.view(Bb, Ob), out_dim)
                return g

            if flat.numel() == n_pde*n_pde + n_ic:
                w_pde = _apply_pde_matrix_block(flat[: n_pde*n_pde])
                w_ic  = flat[n_pde*n_pde : ] if n_ic > 0 else None
                g = self.pde_weight * self._pde_vjp_from_cache(cache, w_pde.view(Bp, Op), out_dim)
                if w_ic is not None and n_ic > 0 and mc_ic is not None:
                    g_fn = (getattr(self.Kern.base,   'analytic_vjp_from_cache', None)
                        or getattr(self.Kern.target, 'vjp'))
                    g = g - self.ic_weight * g_fn(mc_ic, w_ic.view(-1, 1), out_dim)
                return g

            if flat.numel() == n_pde*n_pde + n_bc + n_ic:
                w_pde = _apply_pde_matrix_block(flat[: n_pde*n_pde])
                off   = n_pde*n_pde
                w_bc  = flat[off : off + n_bc] if n_bc > 0 else None
                off  += n_bc
                w_ic  = flat[off : off + n_ic] if n_ic > 0 else None

                g = self.pde_weight * self._pde_vjp_from_cache(cache, w_pde.view(Bp, Op), out_dim)
                if w_bc is not None and n_bc > 0 and mc_bc is not None:
                    g_fn = (getattr(self.Kern.base,   'analytic_vjp_from_cache', None)
                        or getattr(self.Kern.target, 'vjp'))
                    g = g - self.bc_weight * g_fn(mc_bc, w_bc.view(Bb, Ob), out_dim)
                if w_ic is not None and n_ic > 0 and mc_ic is not None:
                    g_fn = (getattr(self.Kern.base,   'analytic_vjp_from_cache', None)
                        or getattr(self.Kern.target, 'vjp'))
                    g = g - self.ic_weight * g_fn(mc_ic, w_ic.view(-1, 1), out_dim)
                return g

        # ---------- PURE VECTOR cases (no PDE matrix) ----------
        total = n_pde + n_bc + n_ic
        if flat.numel() == total:
            off = 0
            w_pde = flat[off : off + n_pde].view(Bp, Op) if n_pde > 0 else None
            off  += n_pde
            w_bc  = flat[off : off + n_bc].view(Bb, Ob) if n_bc  > 0 else None
            off  += n_bc
            w_ic  = flat[off : off + n_ic].view(-1, 1)   if n_ic  > 0 else None

            g = 0
            if w_pde is not None:
                g = g + self.pde_weight * self._pde_vjp_from_cache(cache, w_pde, out_dim)
            if w_bc is not None and mc_bc is not None:
                g_fn = (getattr(self.Kern.base,   'analytic_vjp_from_cache', None)
                    or getattr(self.Kern.target, 'vjp'))
                g = g - self.bc_weight * g_fn(mc_bc, w_bc, out_dim)
            if w_ic is not None and mc_ic is not None:
                g_fn = (getattr(self.Kern.base,   'analytic_vjp_from_cache', None)
                    or getattr(self.Kern.target, 'vjp'))
                g = g - self.ic_weight * g_fn(mc_ic, w_ic, out_dim)
            return g

        if flat.numel() == n_pde and n_pde > 0:
            return self.pde_weight * self._pde_vjp_from_cache(cache, flat.view(Bp, Op), out_dim)
        if flat.numel() == n_bc and n_bc > 0 and mc_bc is not None:
            g_fn = (getattr(self.Kern.base,   'analytic_vjp_from_cache', None)
                or getattr(self.Kern.target, 'vjp'))
            return -self.bc_weight * g_fn(mc_bc, flat.view(Bb, Ob), out_dim)
        if flat.numel() == n_ic and n_ic > 0 and mc_ic is not None:
            g_fn = (getattr(self.Kern.base,   'analytic_vjp_from_cache', None)
                or getattr(self.Kern.target, 'vjp'))
            return -self.ic_weight * g_fn(mc_ic, flat.view(-1, 1), out_dim)

        # ---------- otherwise: shape mismatch ----------
        raise RuntimeError(
            f"PDE vjp: unexpected weight length {flat.numel()} "
            f"(expected one of: n_pde={n_pde}, n_bc={n_bc}, n_ic={n_ic}, "
            f"n_pde+n_bc={n_pde+n_bc}, n_pde+n_ic={n_pde+n_ic}, "
            f"n_pde+n_bc+n_ic={total}, n_pde^2={n_pde*n_pde}, "
            f"n_pde^2+n_bc={n_pde*n_pde+n_bc}, n_pde^2+n_ic={n_pde*n_pde+n_ic}, "
            f"n_pde^2+n_bc+n_ic={n_pde*n_pde+n_bc+n_ic}; "
            f"Bp={Bp}, Op={Op}, Bb={Bb}, Ob={Ob})."
        )

    def jvp(self, cache, v, out_dim=None):
        """
        Return J·v for all rows [PDE | BC | IC] with a consistent shape [n_rows, ny].
        Handles a variety of return shapes from kernel helpers and avoids cat() shape errors.
        """
        # number of RHS columns (multi-RHS if v is [P,ny])
        ny = int(v.shape[1]) if (isinstance(v, torch.Tensor) and v.ndim == 2) else 1

        # row counts
        Bp, Op, n_pde, Bb, Ob, n_bc = self._pde_bc_counts(cache)
        n_ic = int(cache.get('n_ic', 0))

        def _canon(t, nrows, ny):
            """
            Canonicalize a JVP block to shape [nrows, ny].
            Accepts tensors like [B], [B,1], [B,ny], [B,O], [B,O,ny], or already flattened.
            """
            if t is None:
                return cache['y'].new_zeros(nrows, ny)

            # Ensure we always have at least 2 dims: [..., ny]
            if t.ndim == 0:
                t = t.view(1, 1)
            elif t.ndim == 1:
                t = t.unsqueeze(-1)  # [rows, 1]

            # If there are >2 dims, flatten all but the last into rows
            if t.ndim > 2:
                t = t.reshape(-1, t.shape[-1])

            # Now t is [rows, lastdim]. Make lastdim be ny.
            if t.shape[-1] == 1 and ny > 1:
                t = t.expand(t.shape[0], ny)
            elif t.shape[-1] != ny:
                # If we get a single column but ny==1 that’s fine; otherwise try to reshape
                if ny == 1:
                    t = t.reshape(-1, 1)
                else:
                    # last resort: if total size matches, reshape
                    if t.numel() == (nrows * ny):
                        t = t.reshape(nrows, ny)
                    else:
                        raise RuntimeError(f"JVP block has incompatible trailing size: "
                                        f"got {t.shape[-1]}, need ny={ny}")

            # Finally ensure the row count is nrows
            if t.shape[0] != nrows:
                # If it’s [B,ny] and we need [B*O,ny] with O==1, this is fine. Otherwise flatten.
                t = t.reshape(-1, ny)
                if t.shape[0] != nrows:
                    raise RuntimeError(f"JVP block has {t.shape[0]} rows, expected {nrows}")

            return t

        # --- PDE block (OU/advection linearization) ---
        g_pde = self._pde_jvp_from_cache(cache, v, out_dim)   # usually [Bp,1]
        g = self.pde_weight * _canon(g_pde, n_pde, ny)        # → [n_pde, ny]

        # --- BC tail (residual semantics → leading minus) ---
        mc_bc = cache.get('model_cache_bc', None)
        if mc_bc is not None and self.bc_weight != 0.0 and mc_bc['f'].numel() > 0 and n_bc > 0:
            j_fn = getattr(self.Kern.base, 'analytic_jvp_from_cache', None) or getattr(self.Kern.target, 'jvp')
            g_bc = j_fn(mc_bc, v, out_dim)
            g_bc = _canon(g_bc, n_bc, ny)                     # → [n_bc, ny]
            g    = torch.cat([g, - self.bc_weight * g_bc], dim=0)

        # --- IC tail (residual semantics → leading minus) ---
        mc_ic = cache.get('model_cache_ic', None)
        if mc_ic is not None and self.ic_weight > 0.0 and n_ic > 0:
            j_fn = getattr(self.Kern.base, 'analytic_jvp_from_cache', None) or getattr(self.Kern.target, 'jvp')
            g_ic = j_fn(mc_ic, v, out_dim)
            g_ic = _canon(g_ic, n_ic, ny)                     # → [n_ic, ny]
            g    = torch.cat([g, - self.ic_weight * g_ic], dim=0)

        return g

    def diag(self, cache, out_dim=None, **kw):
        if self._prefer_row_vjp_assembly(cache):
            return self._diag_by_rows_vjp(cache, out_dim=out_dim)
        return self._diag_by_jvp(cache, out_dim)

    def dense(self, cache, out_dim=None, **kw):
        if self._prefer_row_vjp_assembly(cache):
            return self._dense_by_rows_vjp(cache, out_dim=out_dim)
        return self._dense_by_jvp(cache, out_dim)


class FokkerPlanck2D_SegmentedAdaptor(PDESegmentedAdaptor):
    """
    2D time-dependent Fokker-Planck adaptor for joint p(x, q, t).

    Implemented mode:
    - "ou": correlated 2D Ornstein-Uhlenbeck process with linear drift and
      constant diffusion:
          dX = mu_x * X dt + sigma_x dW_x
          dQ = mu_q * Q dt + sigma_q (rho dW_x + sqrt(1-rho^2) dW_q)
    """

    def __init__(
        self,
        kernel,
        *,
        mu_x=0.0,
        mu_q=0.0,
        sigma_x=1.0,
        sigma_q=1.0,
        rho=0.0,
        mode="ou",
        x_bounds=None,
        q_bounds=None,
        t_ic=0.0,
        ic_sampler=None,
        ic_weight=0.0,
        n_ic=256,
        ic_fn=None,
        ic_params=None,
        **kwargs,
    ):
        super().__init__(kernel, **kwargs)
        self.mu_x = float(mu_x)
        self.mu_q = float(mu_q)
        self.sigma_x = float(sigma_x)
        self.sigma_q = float(sigma_q)
        self.rho = float(rho)
        self.mode = str(mode).lower()
        self.ic_weight = float(ic_weight)
        self.n_ic = int(n_ic)
        self._xic = None

        self.x_bounds = x_bounds
        self.q_bounds = q_bounds
        self.t_ic = float(t_ic)
        self.ic_sampler = ic_sampler
        self.ic_fn = ic_fn
        self.ic_params = ic_params

        if self.mode not in {"ou"}:
            raise ValueError(f"Unknown FP2D mode: {mode}")
        if not (-1.0 <= self.rho <= 1.0):
            raise ValueError("rho must be in [-1, 1].")
        if self.sigma_x < 0.0 or self.sigma_q < 0.0:
            raise ValueError("sigma_x and sigma_q must be non-negative.")

        self._mu_sum = self.mu_x + self.mu_q
        self._D_xx = self.sigma_x * self.sigma_x
        self._D_qq = self.sigma_q * self.sigma_q
        self._D_xq = self.rho * self.sigma_x * self.sigma_q

    # ---- helpers --------------------------------------------------------------

    def _bm(self):
        return (
            getattr(self.Kern, "target", None)
            or getattr(self.Kern, "base", None)
            or getattr(self, "base_model", None)
            or getattr(self, "model", None)
        )

    def _split_xqt(self, X, bm):
        Nx = int(getattr(bm, "Nx_size", 2))
        xq = X[:, :Nx]
        t = X[:, Nx : Nx + 1]
        return xq, t

    def _forward_p(self, xq, t, bm):
        return bm(xq, t) if bool(getattr(bm, "time_conditioned", False)) else bm(xq)

    def _derivs(self, xq, t, bm, mc=None):
        if mc is not None and all(
            k in mc and mc[k] is not None for k in ("df_dx", "d2f_dx2", "df_dt")
        ):
            pt = mc["df_dt"]
            gx = mc["df_dx"]
            hx = mc["d2f_dx2"]

            if pt.ndim == 2:
                pt = pt[:, 0:1]
            elif pt.ndim == 1:
                pt = pt.view(-1, 1)
            else:
                pt = pt.reshape(pt.shape[0], -1)[:, 0:1]

            if gx.ndim == 3:
                gx = gx[:, 0, :]
            elif gx.ndim == 2:
                pass
            else:
                gx = gx.reshape(gx.shape[0], -1)

            if hx.ndim == 4:
                hx = hx[:, 0, :, :]
            elif hx.ndim == 3:
                pass
            else:
                B = hx.shape[0]
                Nx = int(getattr(bm, "Nx_size", 2))
                hx = hx.reshape(B, Nx, Nx)

            px = gx[:, 0:1]
            pq = gx[:, 1:2]
            pxx = hx[:, 0:1, 0:1].reshape(-1, 1)
            pxq = 0.5 * (hx[:, 0:1, 1:2] + hx[:, 1:2, 0:1]).reshape(-1, 1)
            pqq = hx[:, 1:2, 1:2].reshape(-1, 1)
            return pt, px, pq, pxx, pxq, pqq

        grad = bm.grad(xq, t)       # [B,1,2]
        hess = bm.grad_grad(xq, t)  # [B,1,2,2]
        tgrad = bm.tgrad(xq, t)     # [B,1]
        px = grad[:, 0, 0:1]
        pq = grad[:, 0, 1:2]
        pxx = hess[:, 0, 0:1, 0:1].reshape(-1, 1)
        pxq = 0.5 * (hess[:, 0, 0:1, 1:2] + hess[:, 0, 1:2, 0:1]).reshape(-1, 1)
        pqq = hess[:, 0, 1:2, 1:2].reshape(-1, 1)
        return tgrad[:, 0:1], px, pq, pxx, pxq, pqq

    @staticmethod
    def _canonical_scalar_jvp(t, B, ny):
        if t is None:
            return None
        if t.ndim == 0:
            t = t.view(1, 1)
        elif t.ndim == 1:
            if t.numel() == B:
                t = t.view(B, 1)
            elif t.numel() == B * ny:
                t = t.view(B, ny)
            else:
                t = t.reshape(B, -1)
        elif t.ndim == 2:
            if t.shape[0] == B:
                pass
            elif t.numel() == B * ny:
                t = t.reshape(B, ny)
            else:
                t = t.reshape(B, -1)
        elif t.ndim == 3 and t.shape[0] == B and t.shape[1] == 1:
            t = t[:, 0, :]
        else:
            t = t.reshape(B, -1)

        if t.shape[1] == 1 and ny > 1:
            t = t.expand(B, ny)
        elif t.shape[1] != ny:
            if t.numel() == B * ny:
                t = t.reshape(B, ny)
            elif ny == 1:
                t = t[:, :1]
            else:
                raise RuntimeError(
                    f"Scalar JVP trailing size mismatch: got {tuple(t.shape)}, ny={ny}."
                )
        return t

    @staticmethod
    def _canonical_grad_jvp(t, B, Nx, ny):
        if t.ndim == 2 and t.shape == (B, Nx):
            g = t.unsqueeze(-1)
        elif t.ndim == 3:
            if t.shape == (B, 1, Nx):
                g = t[:, 0, :].unsqueeze(-1)
            elif t.shape == (B, Nx, ny):
                g = t
            elif t.shape == (B, 1, ny) and Nx == 1:
                g = t
            elif t.shape == (B, 1, Nx) and ny == 1:
                g = t[:, 0, :].unsqueeze(-1)
            else:
                if t.numel() == B * Nx * ny:
                    g = t.reshape(B, Nx, ny)
                else:
                    raise RuntimeError(f"Unexpected grad JVP shape: {tuple(t.shape)}")
        elif t.ndim == 4 and t.shape == (B, 1, Nx, ny):
            g = t[:, 0, :, :]
        else:
            if t.numel() == B * Nx * ny:
                g = t.reshape(B, Nx, ny)
            elif t.numel() == B * Nx and ny == 1:
                g = t.reshape(B, Nx, 1)
            else:
                raise RuntimeError(f"Unexpected grad JVP shape: {tuple(t.shape)}")

        if g.shape[-1] == 1 and ny > 1:
            g = g.expand(B, Nx, ny)
        elif g.shape[-1] != ny:
            raise RuntimeError(f"Grad JVP trailing size mismatch: got {tuple(g.shape)}, ny={ny}")
        return g

    @staticmethod
    def _canonical_hess_jvp(t, B, Nx, ny):
        if t.ndim == 3 and t.shape == (B, Nx, Nx):
            h = t.unsqueeze(-1)
        elif t.ndim == 4:
            if t.shape == (B, 1, Nx, Nx):
                h = t[:, 0, :, :].unsqueeze(-1)
            elif t.shape == (B, Nx, Nx, ny):
                h = t
            elif t.shape == (B, Nx, Nx, 1):
                h = t
            else:
                if t.numel() == B * Nx * Nx * ny:
                    h = t.reshape(B, Nx, Nx, ny)
                else:
                    raise RuntimeError(f"Unexpected Hessian JVP shape: {tuple(t.shape)}")
        elif t.ndim == 5 and t.shape == (B, 1, Nx, Nx, ny):
            h = t[:, 0, :, :, :]
        else:
            if t.numel() == B * Nx * Nx * ny:
                h = t.reshape(B, Nx, Nx, ny)
            elif t.numel() == B * Nx * Nx and ny == 1:
                h = t.reshape(B, Nx, Nx, 1)
            else:
                raise RuntimeError(f"Unexpected Hessian JVP shape: {tuple(t.shape)}")

        if h.shape[-1] == 1 and ny > 1:
            h = h.expand(B, Nx, Nx, ny)
        elif h.shape[-1] != ny:
            raise RuntimeError(f"Hessian JVP trailing size mismatch: got {tuple(h.shape)}, ny={ny}")
        return h

    # ---- IC target ------------------------------------------------------------

    def initial_condition(self, xic):
        xq = xic[:, 0:2]

        if callable(self.ic_fn):
            return self.ic_fn(xq)

        if self.ic_params is None:
            raise ValueError(
                "No initial condition specified: provide ic_fn= or "
                "ic_params=(x0, q0, sigma_x0, sigma_q0[, rho0])."
            )

        if len(self.ic_params) == 4:
            x0, q0, sigma_x0, sigma_q0 = self.ic_params
            rho0 = 0.0
        elif len(self.ic_params) == 5:
            x0, q0, sigma_x0, sigma_q0, rho0 = self.ic_params
        else:
            raise ValueError(
                "ic_params must be (x0, q0, sigma_x0, sigma_q0[, rho0])."
            )

        x = xq[:, 0:1]
        q = xq[:, 1:2]

        x0 = x.new_tensor(float(x0))
        q0 = q.new_tensor(float(q0))
        sx = x.new_tensor(float(sigma_x0)).clamp_min(1e-12)
        sq = q.new_tensor(float(sigma_q0)).clamp_min(1e-12)
        r = x.new_tensor(float(rho0)).clamp(-0.9999, 0.9999)

        zx = (x - x0) / sx
        zq = (q - q0) / sq
        det = 1.0 - r * r
        norm = 1.0 / (2.0 * math.pi * sx * sq * torch.sqrt(det))
        expo = -0.5 / det * (zx * zx - 2.0 * r * zx * zq + zq * zq)
        return norm * torch.exp(expo)

    # ---- cache building -------------------------------------------------------

    def _get_model_cache(self, X, segments=None, y=None, y_sigma=None):
        bm = self._bm()
        if bm is None:
            raise RuntimeError("Cannot locate base model for cache building.")
        dev = X.device if torch.is_tensor(X) else self._param_device()
        seg = self._segments_or_all(dev, segments)
        Nx = int(getattr(bm, "Nx_size", 2))
        O = int(getattr(bm, "Nout_size", 1))
        if X.ndim != 2:
            raise RuntimeError("Collocation array must be 2D: [B, Nx(+t)].")

        time_cond = bool(getattr(bm, "time_conditioned", False))
        if time_cond:
            if X.size(1) < Nx + 1:
                raise RuntimeError("Expected [x(=Nx cols), t] for time-conditioned model.")
            xq, t = self._split_xqt(X, bm)
            B = xq.size(0)
            if y is None:
                y = torch.zeros(B, O, device=xq.device, dtype=xq.dtype)
            if y_sigma is None:
                y_sigma = torch.ones_like(y)
            try:
                mc = bm.build_cache((xq, t, y, y_sigma), segments=seg)
            except TypeError:
                mc = bm.build_cache((xq, t, y, y_sigma), seg)
            if "W" not in mc:
                I = torch.eye(Nx, device=xq.device, dtype=xq.dtype).view(1, 1, Nx, Nx)
                mc["W"] = I.expand(B, 1, Nx, Nx).contiguous()
            return mc

        xq = X
        B = xq.size(0)
        if y is None:
            y = torch.zeros(B, O, device=xq.device, dtype=xq.dtype)
        if y_sigma is None:
            y_sigma = torch.ones_like(y)
        try:
            mc = bm.build_cache((xq, y, y_sigma), segments=seg)
        except TypeError:
            mc = bm.build_cache((xq, y, y_sigma), seg)
        if "W" not in mc:
            I = torch.eye(Nx, device=xq.device, dtype=xq.dtype).view(1, 1, Nx, Nx)
            mc["W"] = I.expand(B, 1, Nx, Nx).contiguous()
        return mc

    def build_cache(self, data=None, segments=None, **kw):
        base = super().build_cache(data, segments, **kw)

        # Rebuild BC rows with explicit time-conditioned forward, same as FP1D.
        mc_bc = base.get("model_cache_bc", None)
        if mc_bc is not None and self.bc_weight != 0.0 and mc_bc["f"].numel() > 0:
            bm = self._bm()
            xbc = base["xbc"]
            Nx = int(getattr(bm, "Nx_size", 2))
            if (
                bool(getattr(bm, "time_conditioned", False))
                and xbc is not None
                and xbc.size(1) >= Nx + 1
            ):
                xq, t = self._split_xqt(xbc, bm)
                ybc = self.bc_target(xbc)
                u_bc = self._forward_p(xq, t, bm)
                r_bc = ybc - u_bc
                n_pde = base["n_pde"]
                r_pde = base["r"][:n_pde] / max(self.pde_weight, 1e-12)
                base["r"] = torch.cat(
                    [self.pde_weight * r_pde, self.bc_weight * r_bc.reshape(-1)], dim=0
                )
                base["n_bc"] = int(r_bc.numel())

        if self.ic_weight > 0.0 and self._xic is not None:
            xic = self._xic
            bm = self._bm()
            yic = self.initial_condition(xic)
            mc_ic = self._get_model_cache(xic, segments=segments, y=yic)
            xq = xic[:, 0:2]
            t = xic[:, 2:3]
            u_ic = self._forward_p(xq, t, bm)
            r_ic = yic - u_ic
            base["r"] = torch.cat([base["r"], self.ic_weight * r_ic.reshape(-1)], dim=0)
            base["model_cache_ic"] = mc_ic
            base["n_ic"] = int(r_ic.numel())
        else:
            base["n_ic"] = 0

        return base

    # ---- residual -------------------------------------------------------------

    def pde_residual(self, X, mc):
        bm = self._bm()
        if bm is None:
            raise RuntimeError("Could not resolve base model for PDE residuals.")
        Nx = int(getattr(bm, "Nx_size", 2))
        if Nx != 2:
            raise RuntimeError(f"FokkerPlanck2D expects Nx=2, got Nx={Nx}.")
        if X.ndim != 2 or X.size(1) < Nx + 1:
            raise RuntimeError("Expected X=[x,q,t] with Nx+1 columns for time-conditioned model.")

        xq, t = self._split_xqt(X, bm)
        x = xq[:, 0:1]
        q = xq[:, 1:2]
        p = mc["f"] if "f" in mc else self._forward_p(xq, t, bm)
        dp_dt, dp_dx, dp_dq, d2p_xx, d2p_xq, d2p_qq = self._derivs(xq, t, bm, mc)

        if self.mode == "ou":
            res = (
                dp_dt
                + self._mu_sum * p
                + self.mu_x * x * dp_dx
                + self.mu_q * q * dp_dq
                - 0.5
                * (
                    self._D_xx * d2p_xx
                    + 2.0 * self._D_xq * d2p_xq
                    + self._D_qq * d2p_qq
                )
            )
        else:
            raise NotImplementedError(f"Unsupported FP2D mode: {self.mode}")

        return res.reshape(-1, 1)

    # ---- epoch prep (IC cloud) -----------------------------------------------

    def prepare_epoch(self, epoch: int, *, device):
        super().prepare_epoch(epoch, device=device)
        bm = self._bm()
        Nx = int(getattr(bm, "Nx_size", 2))
        if Nx != 2:
            raise RuntimeError(f"FokkerPlanck2D expects Nx=2, got Nx={Nx}.")

        if self.ic_weight <= 0.0 or self.n_ic <= 0:
            self._xic = None
            return

        if callable(self.ic_sampler):
            Xi = self.ic_sampler(self.n_ic, Nx, device, self.dtype)
            Xi = torch.as_tensor(Xi, device=device, dtype=self.dtype)
            if Xi.ndim == 1:
                raise ValueError("ic_sampler must return [n,2] or [n,3] for FP2D.")
            if Xi.size(-1) == 2:
                t0 = torch.full((Xi.size(0), 1), self.t_ic, device=device, dtype=self.dtype)
                self._xic = torch.cat([Xi, t0], dim=1).contiguous()
                return
            if Xi.size(-1) >= 3:
                Xi = Xi[:, :3].clone()
                Xi[:, 2] = self.t_ic
                self._xic = Xi.contiguous()
                return
            raise ValueError("ic_sampler must return [n,2] or [n,3] for FP2D.")

        if self.x_bounds is None or self.q_bounds is None:
            raise ValueError(
                "Provide x_bounds=(x_min,x_max) and q_bounds=(q_min,q_max), "
                "or ic_sampler=..., for FP2D IC sampling."
            )

        x_min, x_max = map(float, self.x_bounds)
        q_min, q_max = map(float, self.q_bounds)

        x_pos = torch.rand(self.n_ic, device=device, dtype=self.dtype) * (x_max - x_min) + x_min
        q_pos = torch.rand(self.n_ic, device=device, dtype=self.dtype) * (q_max - q_min) + q_min
        t_zero = torch.full_like(x_pos, self.t_ic)
        self._xic = torch.stack([x_pos, q_pos, t_zero], dim=1)

    def _pde_jvp_from_cache(self, cache, v, out_dim=None):
        mc = cache["model_cache_pde"]
        X = cache["x"]
        bm = self._bm()
        Nx = int(getattr(bm, "Nx_size", 2))
        if Nx != 2:
            raise RuntimeError(f"FokkerPlanck2D expects Nx=2, got Nx={Nx}.")

        B = X.shape[0]
        ny = int(v.shape[1]) if (isinstance(v, torch.Tensor) and v.ndim == 2) else 1
        get = self.Kern._get

        j_dt_raw = get("tgrad_analytic_jvp_from_cache")(mc, v, None)
        j_f_raw = get("analytic_jvp_from_cache")(mc, v, None)
        j_g_raw = get("grad_analytic_jvp_from_cache")(mc, v, None)
        j_h_raw = get("grad_grad_analytic_jvp_from_cache")(mc, v, None)

        j_dt = self._canonical_scalar_jvp(j_dt_raw, B, ny)    # [B,ny]
        j_f = self._canonical_scalar_jvp(j_f_raw, B, ny)      # [B,ny]
        j_g = self._canonical_grad_jvp(j_g_raw, B, Nx, ny)    # [B,2,ny]
        j_h = self._canonical_hess_jvp(j_h_raw, B, Nx, ny)    # [B,2,2,ny]

        x = X[:, 0:1]
        q = X[:, 1:2]
        j_x = j_g[:, 0, :]
        j_q = j_g[:, 1, :]
        j_xx = j_h[:, 0, 0, :]
        j_xq = 0.5 * (j_h[:, 0, 1, :] + j_h[:, 1, 0, :])
        j_qq = j_h[:, 1, 1, :]

        g = (
            j_dt
            + self._mu_sum * j_f
            + self.mu_x * x * j_x
            + self.mu_q * q * j_q
            - 0.5
            * (
                self._D_xx * j_xx
                + 2.0 * self._D_xq * j_xq
                + self._D_qq * j_qq
            )
        )

        return g if ny > 1 else g.reshape(B, 1)

    def _pde_vjp_from_cache(self, cache, w, out_dim=None):
        mc = cache["model_cache_pde"]
        X = cache["x"]
        bm = self._bm()
        Nx = int(getattr(bm, "Nx_size", 2))
        if Nx != 2:
            raise RuntimeError(f"FokkerPlanck2D expects Nx=2, got Nx={Nx}.")

        w1 = w.view(-1, 1)  # [B,1]
        B = w1.shape[0]
        x = X[:, 0:1]
        q = X[:, 1:2]
        get = self.Kern._get

        g = get("tgrad_analytic_vjp_from_cache")(mc, w1, None)
        g += self._mu_sum * get("analytic_vjp_from_cache")(mc, w1, None)

        wg = torch.zeros(B, 1, Nx, device=w1.device, dtype=w1.dtype)
        wg[:, 0, 0] = self.mu_x * (x[:, 0] * w1[:, 0])
        wg[:, 0, 1] = self.mu_q * (q[:, 0] * w1[:, 0])
        g += get("grad_analytic_vjp_from_cache")(mc, wg, None)

        wH = torch.zeros(B, 1, Nx, Nx, device=w1.device, dtype=w1.dtype)
        c = -0.5 * w1[:, 0]
        wH[:, 0, 0, 0] = c * self._D_xx
        wH[:, 0, 0, 1] = c * self._D_xq
        wH[:, 0, 1, 0] = c * self._D_xq
        wH[:, 0, 1, 1] = c * self._D_qq
        g += get("grad_grad_analytic_vjp_from_cache")(mc, wH, None)
        return g

    def vjp(self, cache, v, out_dim=None):
        """
        Accept either:
        • plain row weights (vector) for all rows [PDE | BC | IC], or
        • a PDE row-operator (flattened n_pde×n_pde) followed by BC and/or IC tails.
        """
        if v is None:
            P = int(self.num_parameters())
            return torch.zeros(1, P, device=cache["x"].device, dtype=cache["x"].dtype)

        # counts
        Bp, Op, n_pde, Bb, Ob, n_bc = self._pde_bc_counts(cache)
        n_ic = int(cache.get("n_ic", 0))
        mc_bc = cache.get("model_cache_bc", None)
        mc_ic = cache.get("model_cache_ic", None)

        flat = v.reshape(-1)

        # Helper: apply PDE matrix block -> row weights via r
        def _apply_pde_matrix_block(vec):
            M = vec.view(n_pde, n_pde)                # [n_pde, n_pde]
            r_full = cache["r"].reshape(-1)           # [n_pde (+ n_bc + n_ic)]
            r_pde = r_full[:n_pde]                    # first n_pde entries
            return M @ r_pde                          # [n_pde]

        # ---------- MATRIX + TAIL(S) cases ----------
        if n_pde > 0:
            if flat.numel() == n_pde * n_pde:
                w_pde = _apply_pde_matrix_block(flat)
                g = self.pde_weight * self._pde_vjp_from_cache(cache, w_pde.view(Bp, Op), out_dim)
                return g

            if flat.numel() == n_pde * n_pde + n_bc:
                w_pde = _apply_pde_matrix_block(flat[: n_pde * n_pde])
                w_bc = flat[n_pde * n_pde :] if n_bc > 0 else None
                g = self.pde_weight * self._pde_vjp_from_cache(cache, w_pde.view(Bp, Op), out_dim)
                if w_bc is not None and n_bc > 0 and mc_bc is not None:
                    g_fn = getattr(self.Kern.base, "analytic_vjp_from_cache", None) or getattr(self.Kern.target, "vjp")
                    g = g - self.bc_weight * g_fn(mc_bc, w_bc.view(Bb, Ob), out_dim)
                return g

            if flat.numel() == n_pde * n_pde + n_ic:
                w_pde = _apply_pde_matrix_block(flat[: n_pde * n_pde])
                w_ic = flat[n_pde * n_pde :] if n_ic > 0 else None
                g = self.pde_weight * self._pde_vjp_from_cache(cache, w_pde.view(Bp, Op), out_dim)
                if w_ic is not None and n_ic > 0 and mc_ic is not None:
                    g_fn = getattr(self.Kern.base, "analytic_vjp_from_cache", None) or getattr(self.Kern.target, "vjp")
                    g = g - self.ic_weight * g_fn(mc_ic, w_ic.view(-1, 1), out_dim)
                return g

            if flat.numel() == n_pde * n_pde + n_bc + n_ic:
                w_pde = _apply_pde_matrix_block(flat[: n_pde * n_pde])
                off = n_pde * n_pde
                w_bc = flat[off : off + n_bc] if n_bc > 0 else None
                off += n_bc
                w_ic = flat[off : off + n_ic] if n_ic > 0 else None

                g = self.pde_weight * self._pde_vjp_from_cache(cache, w_pde.view(Bp, Op), out_dim)
                if w_bc is not None and n_bc > 0 and mc_bc is not None:
                    g_fn = getattr(self.Kern.base, "analytic_vjp_from_cache", None) or getattr(self.Kern.target, "vjp")
                    g = g - self.bc_weight * g_fn(mc_bc, w_bc.view(Bb, Ob), out_dim)
                if w_ic is not None and n_ic > 0 and mc_ic is not None:
                    g_fn = getattr(self.Kern.base, "analytic_vjp_from_cache", None) or getattr(self.Kern.target, "vjp")
                    g = g - self.ic_weight * g_fn(mc_ic, w_ic.view(-1, 1), out_dim)
                return g

        # ---------- PURE VECTOR cases (no PDE matrix) ----------
        total = n_pde + n_bc + n_ic
        if flat.numel() == total:
            off = 0
            w_pde = flat[off : off + n_pde].view(Bp, Op) if n_pde > 0 else None
            off += n_pde
            w_bc = flat[off : off + n_bc].view(Bb, Ob) if n_bc > 0 else None
            off += n_bc
            w_ic = flat[off : off + n_ic].view(-1, 1) if n_ic > 0 else None

            g = 0
            if w_pde is not None:
                g = g + self.pde_weight * self._pde_vjp_from_cache(cache, w_pde, out_dim)
            if w_bc is not None and mc_bc is not None:
                g_fn = getattr(self.Kern.base, "analytic_vjp_from_cache", None) or getattr(self.Kern.target, "vjp")
                g = g - self.bc_weight * g_fn(mc_bc, w_bc, out_dim)
            if w_ic is not None and mc_ic is not None:
                g_fn = getattr(self.Kern.base, "analytic_vjp_from_cache", None) or getattr(self.Kern.target, "vjp")
                g = g - self.ic_weight * g_fn(mc_ic, w_ic, out_dim)
            return g

        if flat.numel() == n_pde and n_pde > 0:
            return self.pde_weight * self._pde_vjp_from_cache(cache, flat.view(Bp, Op), out_dim)
        if flat.numel() == n_bc and n_bc > 0 and mc_bc is not None:
            g_fn = getattr(self.Kern.base, "analytic_vjp_from_cache", None) or getattr(self.Kern.target, "vjp")
            return -self.bc_weight * g_fn(mc_bc, flat.view(Bb, Ob), out_dim)
        if flat.numel() == n_ic and n_ic > 0 and mc_ic is not None:
            g_fn = getattr(self.Kern.base, "analytic_vjp_from_cache", None) or getattr(self.Kern.target, "vjp")
            return -self.ic_weight * g_fn(mc_ic, flat.view(-1, 1), out_dim)

        raise RuntimeError(
            f"FP2D vjp: unexpected weight length {flat.numel()} "
            f"(expected one of: n_pde={n_pde}, n_bc={n_bc}, n_ic={n_ic}, "
            f"n_pde+n_bc={n_pde+n_bc}, n_pde+n_ic={n_pde+n_ic}, "
            f"n_pde+n_bc+n_ic={total}, n_pde^2={n_pde*n_pde}, "
            f"n_pde^2+n_bc={n_pde*n_pde+n_bc}, n_pde^2+n_ic={n_pde*n_pde+n_ic}, "
            f"n_pde^2+n_bc+n_ic={n_pde*n_pde+n_bc+n_ic}; "
            f"Bp={Bp}, Op={Op}, Bb={Bb}, Ob={Ob})."
        )

    def jvp(self, cache, v, out_dim=None):
        """
        Return J·v for all rows [PDE | BC | IC] with a consistent shape [n_rows, ny].
        """
        ny = int(v.shape[1]) if (isinstance(v, torch.Tensor) and v.ndim == 2) else 1

        Bp, Op, n_pde, Bb, Ob, n_bc = self._pde_bc_counts(cache)
        n_ic = int(cache.get("n_ic", 0))

        def _canon(t, nrows, ny):
            if t is None:
                return cache["y"].new_zeros(nrows, ny)
            if t.ndim == 0:
                t = t.view(1, 1)
            elif t.ndim == 1:
                t = t.unsqueeze(-1)
            if t.ndim > 2:
                t = t.reshape(-1, t.shape[-1])
            if t.shape[-1] == 1 and ny > 1:
                t = t.expand(t.shape[0], ny)
            elif t.shape[-1] != ny:
                if ny == 1:
                    t = t.reshape(-1, 1)
                elif t.numel() == (nrows * ny):
                    t = t.reshape(nrows, ny)
                else:
                    raise RuntimeError(
                        f"JVP block has incompatible trailing size: got {t.shape[-1]}, need ny={ny}"
                    )
            if t.shape[0] != nrows:
                t = t.reshape(-1, ny)
                if t.shape[0] != nrows:
                    raise RuntimeError(f"JVP block has {t.shape[0]} rows, expected {nrows}")
            return t

        g_pde = self._pde_jvp_from_cache(cache, v, out_dim)
        g = self.pde_weight * _canon(g_pde, n_pde, ny)

        mc_bc = cache.get("model_cache_bc", None)
        if mc_bc is not None and self.bc_weight != 0.0 and mc_bc["f"].numel() > 0 and n_bc > 0:
            j_fn = getattr(self.Kern.base, "analytic_jvp_from_cache", None) or getattr(self.Kern.target, "jvp")
            g_bc = j_fn(mc_bc, v, out_dim)
            g_bc = _canon(g_bc, n_bc, ny)
            g = torch.cat([g, -self.bc_weight * g_bc], dim=0)

        mc_ic = cache.get("model_cache_ic", None)
        if mc_ic is not None and self.ic_weight > 0.0 and n_ic > 0:
            j_fn = getattr(self.Kern.base, "analytic_jvp_from_cache", None) or getattr(self.Kern.target, "jvp")
            g_ic = j_fn(mc_ic, v, out_dim)
            g_ic = _canon(g_ic, n_ic, ny)
            g = torch.cat([g, -self.ic_weight * g_ic], dim=0)

        return g

    def diag(self, cache, out_dim=None, **kw):
        if self._prefer_row_vjp_assembly(cache):
            return self._diag_by_rows_vjp(cache, out_dim=out_dim)
        return self._diag_by_jvp(cache, out_dim)

    def dense(self, cache, out_dim=None, **kw):
        if self._prefer_row_vjp_assembly(cache):
            return self._dense_by_rows_vjp(cache, out_dim=out_dim)
        return self._dense_by_jvp(cache, out_dim)


class PDEAutogradAdaptor(AutogradAdaptor):
    residual_rows_change_on_prepare = True

    def __init__(self, model, n_collocation=2048, sampler=None, dtype=torch.float64):
        super().__init__(model); self.n_collocation=n_collocation; self.sampler=sampler; self.dtype=dtype
        self._order=[n for n,_ in self.model.named_parameters()]
        self._specs=[(n,p.shape,p.numel()) for n,p in self.model.named_parameters()]
        self._P=sum(m for _,_,m in self._specs)

    def _Nx(self):
        return getattr(self.model,'Nx_size', None) or next(iter(self.model.parameters())).shape[1]

    def _sample_x(self, device):
        Nx=self._Nx()
        if self.sampler is None: return torch.rand(self.n_collocation, Nx, device=device, dtype=self.dtype)
        return self.sampler(self.n_collocation, Nx, device, self.dtype)

    def prepare_epoch(self, epoch:int, *, device):
        self._x=self._sample_x(device)
        return True

    def pde_residual(self, model, x): raise NotImplementedError

    def build_cache(self, **kw):
        r=self.pde_residual(self.model, self._x); return {'x':self._x,'r':r}

    def residuals(self, cache, detach=True, **kw):
        r=cache['r']; r=r.reshape(-1); return r.detach() if detach else r

    def _params_buffers(self):
        pd={n:p for n,p in self.model.named_parameters()}
        bd={n:b for n,b in self.model.named_buffers()}
        return pd,bd

    def _residual_flat_fn(self, x):
        pd0,bd0=self._params_buffers()
        def f(pd):
            m=torch.func.functional_call(self.model,(pd,bd0))
            return self.pde_residual(m,x).reshape(-1)
        return f

    def vjp(self, cache, w, out_dim=None, **kw):
        x=cache['x']; f=self._residual_flat_fn(x); pd0,_=self._params_buffers()
        _,V=torch.func.vjp(f,pd0); g=V(w.reshape(-1))[0]
        return torch.cat([g[k].reshape(-1) for k in self._order]).unsqueeze(0)

    def _unflatten(self, v):
        out={}; i=0
        for (n,shape,num) in self._specs:
            out[n]=v[i:i+num].view(shape); i+=num
        return out

    def jvp(self, cache, v, out_dim=None, **kw):
        x=cache['x']; f=self._residual_flat_fn(x); pd0,_=self._params_buffers()
        v=v.view(-1); pd_tan=self._unflatten(v); _,j=torch.func.jvp(f,(pd0,),(pd_tan,))
        return j.reshape(1,-1)
