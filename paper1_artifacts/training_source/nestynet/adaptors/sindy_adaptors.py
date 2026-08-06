# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

from typing import List, Optional, Sequence

import torch

from nestynet.adaptors import LAProvider

# -----------------------------------------------------------------------------
# 1.  Analytic feature objects (value + first derivative, optional 2nd)
# -----------------------------------------------------------------------------


class LibFn:
    """Analytic feature  φ(z) with derivatives.

    z is a *row vector*  (B, d).  Implementations must return:
      • __call__(z)  → (B, d)   # one column per state dim
      • dphi(z)      → (B, d)   # ∂φ/∂z_k element‑wise
    Optionally d2phi(z) for higher‑order needs.
    """

    def __call__(self, z: torch.Tensor) -> torch.Tensor:  # value
        raise NotImplementedError

    def dphi(self, z: torch.Tensor) -> torch.Tensor:  # first derivative
        raise NotImplementedError

    def d2phi(self, z: torch.Tensor) -> Optional[torch.Tensor]:
        return None


# ----- concrete primitives ----------------------------------------------------
class Identity(LibFn):
    def __call__(self, z):
        return z

    def dphi(self, z):
        return torch.ones_like(z)


class Power(LibFn):
    def __init__(self, k: int):
        self.k = k

    def __call__(self, z):
        return z**self.k

    def dphi(self, z):
        return self.k * z ** (self.k - 1)


class Reciprocal(LibFn):
    def __call__(self, z):
        return 1.0 / z

    def dphi(self, z):
        return -1.0 / z**2


class Exp(LibFn):
    def __call__(self, z):
        return torch.exp(z)

    def dphi(self, z):
        return torch.exp(z)


class Log(LibFn):
    def __call__(self, z):
        return torch.log(z)

    def dphi(self, z):
        return 1.0 / z


class Sin(LibFn):
    def __call__(self, z):
        return torch.sin(z)

    def dphi(self, z):
        return torch.cos(z)


class Cos(LibFn):
    def __call__(self, z):
        return torch.cos(z)

    def dphi(self, z):
        return -torch.sin(z)


class Tan(LibFn):
    def __call__(self, z):
        return torch.tan(z)

    def dphi(self, z):
        return 1.0 / torch.cos(z) ** 2


class Constant:
    def __call__(self, z): return torch.ones(z.size(0), 1, device=z.device, dtype=z.dtype)
    def dphi(self, z): return torch.zeros(z.size(0), 1, z.size(1), device=z.device, dtype=z.dtype)


class Shift:
    def __init__(self, k): self.k = int(k)
    def __call__(self, z): return torch.roll(z, self.k, dims=1)        # (B,d)
    def dphi(self, z):
        B,d = z.shape; D = torch.zeros(B,d,d, device=z.device, dtype=z.dtype)
        idx = (torch.arange(d, device=z.device) - self.k) % d
        D[:, torch.arange(d), idx] = 1
        return D


class PairProd:
    def __init__(self, k1, k2): self.k1, self.k2 = int(k1), int(k2)
    def __call__(self, z):
        return torch.roll(z, self.k1, dims=1) * torch.roll(z, self.k2, dims=1)  # (B,d)
    def dphi(self, z):
        B,d = z.shape; D = torch.zeros(B,d,d, device=z.device, dtype=z.dtype)
        X1, X2 = torch.roll(z, self.k1, 1), torch.roll(z, self.k2, 1)
        j1 = (torch.arange(d, device=z.device) - self.k1) % d
        j2 = (torch.arange(d, device=z.device) - self.k2) % d
        D[:, torch.arange(d), j1] = X2
        D[:, torch.arange(d), j2] += X1
        return D

# -----------------------------------------------------------------------------
# 2.  Library builder – stacks all features horizontally
# -----------------------------------------------------------------------------

def build_library(z: torch.Tensor, funcs):
    B, d = z.shape
    vals, grads = [], []
    dev, dtype = z.device, z.dtype
    def ar(n):
        return torch.arange(n, device=dev)

    for fn in funcs:
        v = fn(z)          # (B,d) or (B,q)
        g = fn.dphi(z)     # (B,d)  or (B,q,d)

        if g.ndim == 2:
            # elementwise: v ∈ (B,d), g ∈ (B,d) meaning ∂φ_i/∂z_i per i
            if v.ndim != 2 or v.shape[1] != d or g.shape[1] != d:
                raise ValueError(f"{fn.__class__.__name__}: expected v,g shapes (B,d),(B,d); got {tuple(v.shape)}, {tuple(g.shape)}")
            G = torch.zeros(B, d, d, device=dev, dtype=dtype)   # place along diagonal
            idx = ar(d)
            G[:, idx, idx] = g
            vals.append(v)          # contributes d columns
            grads.append(G)         # (B,d,d)

        elif g.ndim == 3 and g.shape[-1] == d:
            # wide: v ∈ (B,q), g ∈ (B,q,d)
            if v.ndim != 2 or v.shape[0] != B or v.shape[1] != g.shape[1]:
                raise ValueError(f"{fn.__class__.__name__}: v shape {tuple(v.shape)} incompatible with g {tuple(g.shape)}")
            vals.append(v)
            grads.append(g)

        else:
            raise ValueError(f"{fn.__class__.__name__}: dphi must be (B,d) or (B,q,d), got {tuple(g.shape)}")

    Θ  = torch.cat(vals,  dim=1)    # (B, L)
    dΘ = torch.cat(grads, dim=1)    # (B, L, d)
    return Θ, dΘ

# -----------------------------------------------------------------------------
# 3.  Analytic SINDy adaptor (no autograd)
# -----------------------------------------------------------------------------

class AnalyticSINDy(torch.nn.Module, LAProvider):
    def __init__(self, upstream: torch.nn.Module, lib_funcs: List[LibFn], n_outputs: int = 1):
        super().__init__()
        self.up = upstream
        # --- IMPORTANT for nesting ------------------------------------------
        # Tell the optimizer registry that our upstream node is *owned* by us:
        # it should not expose its parameters as a separate provider slice.
        try:
            setattr(self.up, "_suppress_self_in_registry", True)
        except Exception:
            pass
        self.F = lib_funcs
        with torch.no_grad():
            z_dummy = torch.zeros(1, getattr(upstream, "O", 1))
            Θ_dummy, _ = build_library(z_dummy, lib_funcs)
            L = Θ_dummy.shape[1]
        self.c = torch.nn.Parameter(torch.zeros(L, n_outputs))
        self.register_buffer("mask", torch.ones_like(self.c, dtype=torch.bool))
        self.O = n_outputs

    def freeze(self, idxs: Sequence[int]): self.mask[idxs, :] = False
    def activate(self, idxs: Sequence[int]): self.mask[idxs, :] = True

    def forward(self, x):
        z = self.up(x); Θ, _ = build_library(z, self.F)
        f = Θ @ (self.c * self.mask)
        return f.squeeze(-1) if self.O == 1 else f

    def build_cache(self, data, **kw):
        up_cache = self.up.build_cache(data, **kw)
        z = up_cache["f"]; Θ, dΘ = build_library(z, self.F)
        c_eff = self.c * self.mask
        return dict(up=up_cache, Θ=Θ, dΘ=dΘ, c=c_eff, f=Θ @ c_eff,
                    SegmentedModel=False, S=1, Pseg=self.num_parameters(), O=self.O,
                    x=data[0], y=data[1])

    # def num_parameters(self):
    #     p_up = self.up.num_parameters() if hasattr(self.up,"num_parameters") else sum(p.numel() for p in self.up.parameters())
    #     return self.c.numel() + p_up
    def num_parameters(self):
        # If a parent marks *this* adaptor as nested, report 0 to the registry.
        if getattr(self, "_suppress_self_in_registry", False):
            return 0
        # Otherwise we own our coeffs *plus* the raw Parameter tensors of the upstream
        # when that upstream is nested under us; if not, fall back to its own report.
        p_self = self.c.numel()
        if getattr(self.up, "_suppress_self_in_registry", False):
            p_up = sum(p.numel() for p in self.up.parameters())
        else:
            p_up = int(getattr(self.up, "num_parameters",
                               lambda: sum(p.numel() for p in self.up.parameters()))())
        return p_self + p_up

    # ---------- forward-semantics operators ----------
    def _analytic_jvp(self, cache, v, out_dim=None):
        Θ, dΘ, c = cache["Θ"], cache["dΘ"], cache["c"]
        L, O = c.shape
        p_up = v.numel() - L * O
        v_c = v[: L * O].view(L, O) * self.mask.float()
        v_up = v[L * O :]
        if dΘ.ndim == 4 and dΘ.size(2) == 1: dΘ = dΘ.squeeze(2)

        B, d = cache["up"]["f"].shape
        if p_up > 0:
            Jv_up = self.up.analytic_jvp_from_cache(cache["up"], v_up, None)
        else:
            Jv_up = Θ.new_zeros(B, d)

        if out_dim is None:
            term1 = Θ @ v_c                                        # (B,O)
            grad_z = torch.einsum("blj,lo->bjo", dΘ, c)            # (B,d,O)
            term2 = (Jv_up.unsqueeze(-1) * grad_z).sum(1)          # (B,O)
            Jv = term1 + term2
            return Jv.squeeze(-1) if self.O == 1 else Jv
        else:
            k = int(out_dim)
            term1_k = Θ @ v_c[:, k]                                # (B,)
            grad_z_k = torch.einsum("blj,l->bj", dΘ, c[:, k])      # (B,d)
            term2_k = (Jv_up * grad_z_k).sum(1)                    # (B,)
            return term1_k + term2_k

    def _analytic_vjp(self, cache, w, out_dim=None):
        Θ, dΘ, c = cache["Θ"], cache["dΘ"], cache["c"]
        if dΘ.ndim == 4 and dΘ.size(2) == 1: dΘ = dΘ.squeeze(2)

        # ----- multi-output: w ∈ (B,O) -----
        if out_dim is None:
            if w.ndim == 1: w = w[:, None]                  # (B,O)
            g_c = (Θ.T @ w) * self.mask.float()             # (L,O)
            tmp = w @ c.T                                   # (B,L)
            g_z = torch.einsum("bl,blj->bj", tmp, dΘ)       # (B,d)
            g_up = self.up.analytic_vjp_from_cache(cache["up"], g_z, None).reshape(-1)
            return torch.cat([g_c.flatten(), g_up])

        # ----- single output slice: out_dim = k, w ∈ (B,) or (B,1) -----
        k = int(out_dim)
        if w.ndim == 2 and w.size(1) == 1: w = w.squeeze(1) # (B,)
        w_col = w[:, None]                                   # (B,1)

        # grad wrt c: only column k is active
        g_c_full = torch.zeros_like(c)                      # (L,O)
        g_c_full[:, k:k+1] = Θ.T @ w_col                    # (L,1)
        g_c_full = g_c_full * self.mask.float()

        # grad wrt z
        tmp = w_col @ c[:, k:k+1].T                         # (B,L)   uses column k only
        g_z = torch.einsum("bl,blj->bj", tmp, dΘ)           # (B,d)
        g_up = self.up.analytic_vjp_from_cache(cache["up"], g_z, None).reshape(-1)

        return torch.cat([g_c_full.flatten(), g_up])

    analytic_jvp_from_cache = _analytic_jvp
    analytic_vjp_from_cache = _analytic_vjp

    # ---------- LAProvider residual-semantics wrappers ----------
    def jvp(self, cache, v, out_dim=None): return -self._analytic_jvp(cache, v, out_dim)
    def vjp(self, cache, w, out_dim=None): return -self._analytic_vjp(cache, w, out_dim)

    def analytic_Hessian_diag_from_cache(self, cache, out_dim_to_process=None):
        Θ = cache["Θ"]
        # Per-feature base diag (L,), then repeat for O outputs and apply mask.
        base = (Θ**2).sum(0)                                  # (L,)
        L, O = self.c.shape
        diag_c = base.repeat_interleave(O) * self.mask.flatten().to(Θ.dtype)  # (L*O,)
        # Chain upstream diagonal if available; otherwise fall back to zeros.
        try:
            diag_up = self.up.analytic_Hessian_diag_from_cache(cache["up"], out_dim_to_process)
        except AttributeError:
            diag_up = torch.zeros(cache["up"]["Pseg"], device=Θ.device, dtype=Θ.dtype)
        return torch.cat([diag_c, diag_up])

    def residuals(self, cache, data=None, *, track_grad=False):
        y, f = cache["y"], cache["f"]; r = y - f
        return r if track_grad else r.detach()

    def residuals_lm(self, _p, model_fn, data, *, track_grad=False):
        x, y = data
        with torch.set_grad_enabled(track_grad):
            r = y - model_fn(x)
        return r if track_grad else r.detach()

    def parameters(self, recurse=True):
        yield self.c
        if recurse: yield from self.up.parameters()

    def blocks(self, *_, **__):
        P = self.num_parameters()
        dev = next(self.parameters()).device if P else torch.device("cpu")
        gmap = torch.arange(P, device=dev)
        ana = gmap.clone()
        L, O = self.c.shape
        p_c = L * O
        dim = torch.full((P,), -1, dtype=torch.long, device=dev)
        if p_c:
            # Flatten order of c is row-major (l,o): o changes fastest.
            # So parameter i maps to output (i % O).
            dim[:p_c] = torch.arange(p_c, device=dev) % O
        yield dict(global_map=gmap, analytic_map=ana, dimension_map=dim, weight=1.0)

# -----------------------------------------------------------------------------
# 4.  Gated layer with differentiable switches (sigmoid or softmax)
# -----------------------------------------------------------------------------

class GatedSINDy(AnalyticSINDy):
    def __init__(self, upstream: torch.nn.Module, lib_funcs: List[LibFn], *, n_outputs: int = 1, gate: str = "sigmoid", tau_init: float = 2.0):
        super().__init__(upstream, lib_funcs, n_outputs)
        self.logits = torch.nn.Parameter(torch.zeros(self.c.shape[0]))
        self.tau = float(tau_init)
        self.mode = gate.lower()
        assert self.mode in ("sigmoid", "softmax")

    def gate(self):
        if self.mode == "sigmoid":
            g = torch.sigmoid(self.logits / self.tau)
            dgdα = g * (1 - g) / self.tau              # (L,)
        else:
            a = self.logits / self.tau
            g = torch.softmax(a, dim=0)                # (L,)
            dgdα = (torch.diag(g) - g[:, None] * g[None, :]) / self.tau  # (L,L)
        return g, dgdα

    def forward(self, x):
        z = self.up(x); Θ, _ = build_library(z, self.F)
        g, _ = self.gate()
        f = Θ @ (g[:, None].to(Θ.dtype) * self.c * self.mask)
        return f.squeeze(-1) if self.O == 1 else f

    def build_cache(self, data, **kw):
        base = super().build_cache(data, **kw)
        g, dg = self.gate()
        g = g.to(base["Θ"].dtype)
        base["g"] = g; base["dg"] = dg
        base["f"] = base["Θ"] @ (g[:, None] * base["c"])
        return base

    @torch.no_grad()
    def effective_coefficients(self):
        """Return physical coefficients g*c (with mask applied) for reporting."""
        g, _ = self.gate()
        return (g[:, None] * self.c * self.mask).detach()

    @torch.no_grad()
    def consolidate_gates_(self):
        """
        Fold gates into coefficients in-place (sigmoid mode only):
        c <- g*c; set g ≈ 1 afterwards so printed c are physical.
        """
        if self.mode != "sigmoid":
            raise RuntimeError("consolidate_gates_ is only defined for sigmoid gating.")
        g, _ = self.gate()
        self.c.mul_(g[:, None])
        self.logits.data.fill_(10.0)  # g ~ 0.99995

    # def num_parameters(self):
    #     p_up = self.up.num_parameters() if hasattr(self.up,"num_parameters") else sum(p.numel() for p in self.up.parameters())
    #     return self.c.numel() + self.logits.numel() + p_up
    def num_parameters(self):
        # If a parent owns *our* params, we expose 0 to the registry.
        if getattr(self, "_suppress_self_in_registry", False):
            return 0
        p_self = self.c.numel() + self.logits.numel()
        # Own upstream raw Parameters if that upstream is nested under us.
        if getattr(self.up, "_suppress_self_in_registry", False):
            p_up = sum(p.numel() for p in self.up.parameters())
        else:
            p_up = int(getattr(self.up, "num_parameters",
                               lambda: sum(p.numel() for p in self.up.parameters()))())
        return p_self + p_up

    def parameters(self, recurse=True):
        yield self.c; yield self.logits
        if recurse: yield from self.up.parameters()

    # --------- forward-semantics operators ---------
    def _analytic_jvp(self, cache, v, out_dim=None):
        Θ, dΘ, c, g, dg = cache["Θ"], cache["dΘ"], cache["c"], cache["g"], cache["dg"]
        L, O = c.shape
        p_c = L * O; p_a = L; p_up = v.numel() - p_c - p_a
        v_c = v[:p_c].view(L, O) * self.mask.float()
        v_a = v[p_c:p_c+p_a]
        v_up = v[p_c+p_a:]
        if dΘ.ndim == 4 and dΘ.size(2) == 1: dΘ = dΘ.squeeze(2)
        B, d = cache["up"]["f"].shape
        if p_up > 0:
            Jv_up = self.up.analytic_jvp_from_cache(cache["up"], v_up, None)
        else:
            Jv_up = Θ.new_zeros(B, d)

        δg = dg * v_a if dg.ndim == 1 else dg @ v_a               # (L,)

        if out_dim is None:
            term_c = Θ @ (g[:, None] * v_c)                       # (B,O)
            term_a = Θ @ (δg[:, None] * c)                        # (B,O)
            grad_z = torch.einsum("blj,lo->bjo", dΘ, g[:, None] * c)  # (B,d,O)
            term_up = (Jv_up.unsqueeze(-1) * grad_z).sum(1)       # (B,O)
            Jv = term_c + term_a + term_up
            return Jv.squeeze(-1) if self.O == 1 else Jv
        else:
            k = int(out_dim)
            term_c_k = Θ @ (g * v_c[:, k])                        # (B,)
            term_a_k = Θ @ (δg * c[:, k])                         # (B,)
            grad_z_k = torch.einsum("blj,l->bj", dΘ, g * c[:, k]) # (B,d)
            term_up_k = (Jv_up * grad_z_k).sum(1)                 # (B,)
            return term_c_k + term_a_k + term_up_k

    def _analytic_vjp(self, cache, w, out_dim=None):
        Θ, dΘ, c, g, dg = cache["Θ"], cache["dΘ"], cache["c"], cache["g"], cache["dg"]
        if dΘ.ndim == 4 and dΘ.size(2) == 1: dΘ = dΘ.squeeze(2)
        m = self.mask.float()                                # (L,O)

        # ----- multi-output: w ∈ (B,O) -----
        if out_dim is None:
            if w.ndim == 1: w = w[:, None]
            g_c = (Θ.T @ w) * (g[:, None] * m)              # (L,O)
            tmp = w @ ( (g[:, None] * c * m).T )            # (B,L)
            g_z = torch.einsum("bl,blj->bj", tmp, dΘ)       # (B,d)
            g_up = self.up.analytic_vjp_from_cache(cache["up"], g_z, None).reshape(-1)

            # gate gradient: df/dg_l = Θ_{:,l} · (c*mask)_{l,:}
            w_c = w @ ((c * m).T)                           # (B,L)
            g_g = (Θ * w_c).sum(0)                          # (L,)
            g_a = g_g * dg if dg.ndim == 1 else dg.T @ g_g  # (L,)

            return torch.cat([g_c.flatten(), g_a.flatten(), g_up])

        # ----- single output slice: out_dim = k, w ∈ (B,) or (B,1) -----
        k = int(out_dim)
        if w.ndim == 2 and w.size(1) == 1: w = w.squeeze(1)
        w_col = w[:, None]                                   # (B,1)
        mk = m[:, k]                                         # (L,)

        # grad wrt c: only column k
        g_c_full = torch.zeros_like(c)                       # (L,O)
        g_c_full[:, k:k+1] = (Θ.T @ w_col) * (g[:, None] * mk[:, None])  # (L,1)

        # grad wrt z (uses g * c_k * mask_k)
        tmp = w_col @ ((g * (c[:, k] * mk)).unsqueeze(1).T)  # (B,L)
        g_z = torch.einsum("bl,blj->bj", tmp, dΘ)            # (B,d)
        g_up = self.up.analytic_vjp_from_cache(cache["up"], g_z, None).reshape(-1)

        # gate gradient for slice k: df_k/dg_l = Θ_{:,l} · (c_lk * mask_lk)
        w_ck = w_col @ ((c[:, k] * mk).unsqueeze(1).T)       # (B,L)
        g_g = (Θ * w_ck).sum(0)                              # (L,)
        g_a = g_g * dg if dg.ndim == 1 else dg.T @ g_g       # (L,)

        return torch.cat([g_c_full.flatten(), g_a.flatten(), g_up])

    analytic_jvp_from_cache = _analytic_jvp
    analytic_vjp_from_cache = _analytic_vjp
    def jvp(self, cache, v, out_dim=None): return -self._analytic_jvp(cache, v, out_dim)
    def vjp(self, cache, w, out_dim=None): return -self._analytic_vjp(cache, w, out_dim)

    def analytic_Hessian_diag_from_cache(self, cache, out_dim_to_process=None):
        """
        LM diagonal approximation: per-c entry scales with (g*Θ)^2, logits get 0 diag,
        and the upstream provider's diag is chained.
        """
        Θ = cache["Θ"]; g = cache["g"].to(Θ.dtype)                # (L,)
        L, O = self.c.shape
        base = ((Θ * g[None, :])**2).sum(0)                        # (L,)
        diag_c = base.repeat_interleave(O) * self.mask.flatten().to(Θ.dtype)  # (L*O,)
        diag_logits = torch.zeros(L, device=Θ.device, dtype=Θ.dtype)
        try:
            diag_up = self.up.analytic_Hessian_diag_from_cache(cache["up"], out_dim_to_process)
        except AttributeError:
            diag_up = torch.zeros(cache["up"]["Pseg"], device=Θ.device, dtype=Θ.dtype)
        return torch.cat([diag_c, diag_logits, diag_up])

    def blocks(self, *_, **__):
        P = self.num_parameters()
        dev = next(self.parameters()).device if P else torch.device("cpu")
        gmap = torch.arange(P, device=dev); ana = gmap.clone()
        L, O = self.c.shape; p_c = L*O
        dim = torch.full((P,), -1, dtype=torch.long, device=dev)
        if p_c:
            # Flatten order is row-major for c: (l,o) with o changing fastest
            dim[:p_c] = torch.arange(p_c, device=dev) % O
        yield dict(global_map=gmap, analytic_map=ana, dimension_map=dim, weight=1.0)

