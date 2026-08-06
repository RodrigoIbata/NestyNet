# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

import math
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

import torch
from torch.utils.data import DataLoader, TensorDataset

import nestynet
from nestynet.adaptors.PDE_BCs import PDESegmentedAdaptorBC, PeriodicBC
from nestynet.default_setup import dtype, initialize_environment
from nestynet.optimizer import LMConfig, Predictive_LM_Optimizer

prng_global = initialize_environment(seed=42)


def getenv_int(name: str, default: int) -> int:
    return int(os.environ.get(name, str(default)))


def getenv_float(name: str, default: float) -> float:
    return float(os.environ.get(name, str(default)))

def configure_runtime_caches():
    cache_root = os.path.join(os.path.dirname(__file__), ".runtime_cache")
    mpl_dir = os.path.join(cache_root, "mpl")
    xdg_dir = os.path.join(cache_root, "xdg")
    os.makedirs(mpl_dir, exist_ok=True)
    os.makedirs(xdg_dir, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", mpl_dir)
    os.environ.setdefault("XDG_CACHE_HOME", xdg_dir)


configure_runtime_caches()

# headless plotting
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
torch.set_default_dtype(dtype)

# ------------------------------ model ---------------------------------------
model_base_name = 'G_Model'
Nout_size   = 1
Nxvars      = 2          # inputs = [x, t]
num_segments= getenv_int("BURGERS_NUM_SEGMENTS", 10)
Gmodel_scale= getenv_float("BURGERS_MODEL_SCALE", 0.1)
NU = getenv_float("BURGERS_NU", 0.01)
N_COLLOCATION = getenv_int("BURGERS_COLL", 2048)
N_BC = getenv_int("BURGERS_N_BC", 1024)
N_IC = getenv_int("BURGERS_N_IC", 1024)
PDE_WEIGHT = getenv_float("BURGERS_PDE_WEIGHT", 0.2)
BC_WEIGHT = getenv_float("BURGERS_BC_WEIGHT", 20.0)
IC_WEIGHT = getenv_float("BURGERS_IC_WEIGHT", 35.0)
MAX_EPOCHS = getenv_int("BURGERS_EPOCHS", 120)
PRINT_EVERY = getenv_int("BURGERS_PRINT_EVERY", 50)
SKIP_JAC_SANITY = bool(getenv_int("BURGERS_SKIP_JAC_SANITY", 1))
WARMUP_EPOCHS = getenv_int("BURGERS_WARMUP_EPOCHS", 150)
WARMUP_POINTS = getenv_int("BURGERS_WARMUP_POINTS", 512)
PIN_COLL = bool(getenv_int("BURGERS_PIN_COLL", 1))
PIN_BC = bool(getenv_int("BURGERS_PIN_BC", 1))
PIN_IC = bool(getenv_int("BURGERS_PIN_IC", 1))

model = nestynet.nets.NestyNet_Model(model_base_name, Nout_size, Nxvars,
                                     num_segments, Gmodel_scale, dtype, device).to(device).to(dtype)
seg_adapt = nestynet.adaptors.SegmentedAdaptor(model, segments=torch.arange(num_segments, device=device))

# ------------------------------ provider ------------------------------------
class Burgers1D_TimePeriodic(PDESegmentedAdaptorBC):
    """
    r(x,t) = u_t + u*u_x - nu*u_xx on [0,1]_x × [0,1]_t, periodic in x, IC at t=0.
    This variant uses exact analytic input-derivative paths from the segmented model.
    """
    def __init__(self, kernel, *, nu=0.01, ic_weight=10.0, n_ic=512, time_axis=1,
                 pin_collocation=True, pin_bc=True, pin_ic=True, **kw):
        super().__init__(kernel, **kw)
        self.nu = float(nu)
        self.ic_weight = float(ic_weight); self.n_ic = int(n_ic)
        self.time_axis = int(time_axis); self.space_axis = 1 - self.time_axis
        self.pin_collocation = bool(pin_collocation)
        self.pin_bc = bool(pin_bc)
        self.pin_ic = bool(pin_ic)
        self._xic = None
        self._xbc_L = None
        self._xbc_R = None

    # ---------- helpers -----------------------------------------------------
    def _u_from_cache(self, mc, x):
        fn = None
        try: fn = self.Kern._get('forward_from_cache')
        except Exception: pass
        return fn(mc) if callable(fn) else self.Kern.forward(x)

    def _as_bo(self, value, B, O):
        if value.ndim == 1:
            return value.view(B, 1)
        if value.ndim == 2 and value.shape[0] == B:
            return value
        return value.reshape(B, O)

    def _as_bon(self, value, B, O, Nx):
        if value.ndim == 2 and value.shape == (B, Nx):
            return value.view(B, 1, Nx)
        if value.ndim == 3 and value.shape[:3] == (B, O, Nx):
            return value
        return value.reshape(B, O, Nx)

    def _as_bonn(self, value, B, O, Nx):
        if value.ndim == 3 and value.shape == (B, Nx, Nx):
            return value.view(B, 1, Nx, Nx)
        if value.ndim == 4 and value.shape[:4] == (B, O, Nx, Nx):
            return value
        return value.reshape(B, O, Nx, Nx)

    def _u_jvp(self, mc, v, out_dim=None):
        fn = self.Kern._get('analytic_jvp_from_cache')
        if not callable(fn):
            raise RuntimeError("No analytic forward JVP route available for Burgers provider.")
        return fn(mc, v, out_dim)

    def _u_vjp(self, mc, w, out_dim=None):
        fn = self.Kern._get('analytic_vjp_from_cache')
        if not callable(fn):
            raise RuntimeError("No analytic forward VJP route available for Burgers provider.")
        g = fn(mc, w, out_dim)
        return g if g.dim() == 2 else g.unsqueeze(0)

    def _grad_jvp(self, mc, v, out_dim=None):
        fn = self.Kern._get('grad_analytic_jvp_from_cache')
        if not callable(fn):
            raise RuntimeError("No analytic gradient JVP route available for Burgers provider.")
        return fn(mc, v, out_dim)

    def _grad_vjp(self, mc, w, out_dim=None):
        fn = self.Kern._get('grad_analytic_vjp_from_cache')
        if not callable(fn):
            raise RuntimeError("No analytic gradient VJP route available for Burgers provider.")
        g = fn(mc, w, out_dim)
        return g if g.dim() == 2 else g.unsqueeze(0)

    def _hess_jvp(self, mc, v, out_dim=None):
        fn = self.Kern._get('grad_grad_analytic_jvp_from_cache')
        if not callable(fn):
            raise RuntimeError("No analytic Hessian JVP route available for Burgers provider.")
        return fn(mc, v, out_dim)

    def _hess_vjp(self, mc, w4, out_dim=None):
        fn = self.Kern._get('grad_grad_analytic_vjp_from_cache')
        if not callable(fn):
            raise RuntimeError("No analytic Hessian VJP route available for Burgers provider.")
        g = fn(mc, w4, out_dim)
        return g if g.dim() == 2 else g.unsqueeze(0)

    def _state_derivatives(self, x, mc):
        u = self._u_from_cache(mc, x)
        g = self.Kern.grad(x)
        H = self.Kern.grad_grad(x)
        if g.ndim == 2:
            g = g.unsqueeze(1)
        if H.ndim == 3:
            H = H.unsqueeze(1)
        return u, g, H

    def _build_bc_cache(self, segments, device, dtype):
        if self.bc is None or self.bc_weight <= 0.0 or self.n_bc <= 0:
            return None
        if self._xbc_L is None or self._xbc_R is None or not self.pin_bc:
            self._xbc_L, self._xbc_R = self.bc.sample_pairs(self, self.n_bc, device, dtype)
        xL, xR = self._xbc_L, self._xbc_R
        yL = torch.zeros(xL.size(0), self._nout(), device=device, dtype=dtype)
        yR = torch.zeros_like(yL)
        mcL = self._get_model_cache(xL, segments=segments, y=yL)
        mcR = self._get_model_cache(xR, segments=segments, y=yR)
        uL = self.Kern.forward(xL)
        uR = self.Kern.forward(xR)
        return {'xbc_L': xL, 'xbc_R': xR, 'mc_L': mcL, 'mc_R': mcR, 'r': uL - uR, 'O': mcL['O']}

    # ---- IC definition ----
    def ic_target(self, x_ic):
        return torch.sin(2*math.pi * x_ic[..., self.space_axis:self.space_axis+1])

    def prepare_epoch(self, epoch:int, *, device):
        self._ensure_global_map()
        if getattr(self, "_x", None) is None or not self.pin_collocation:
            self._x = self._sample_x(self.n_collocation, device)
        self._xbc = None
        if self.ic_weight > 0.0 and (self._xic is None or not self.pin_ic):
            B, Nx = self.n_ic, self._Nx()
            x = torch.rand(B, Nx, device=device, dtype=self.dtype)
            x[..., self.time_axis] = 0.0
            self._xic = x
        if not self.pin_bc:
            self._xbc_L = None
            self._xbc_R = None

    # ---------- build_cache: exact derivative caches once per epoch --------
    def build_cache(self, data=None, segments=None, **kw):
        x = self._x
        mc_pde = self._get_model_cache(x, segments=segments)
        u0, g0, H0 = self._state_derivatives(x, mc_pde)
        ux_val = g0[..., self.space_axis]
        ut_val = g0[..., self.time_axis]
        uxx_val = H0[..., self.space_axis, self.space_axis]
        r_pde = ut_val + u0 * ux_val - self.nu * uxx_val

        Bp, Op = x.size(0), mc_pde['O']
        y_pde = torch.zeros(Bp, Op, device=x.device, dtype=x.dtype)
        r_terms = [self.pde_weight * r_pde.reshape(-1)]
        bc_cache = self._build_bc_cache(segments, x.device, x.dtype)
        n_bc = 0
        if bc_cache is not None:
            r_terms.append(self.bc_weight * bc_cache['r'].reshape(-1))
            n_bc = int(bc_cache['r'].numel())
        base = {
            'x': x,
            'y': y_pde,
            'model_cache_pde': mc_pde,
            'r': torch.cat(r_terms),
            'S': mc_pde['S'],
            'Pseg': mc_pde['Pseg'],
            'O': mc_pde['O'],
            'n_pde': int(r_pde.numel()),
            'n_bc': n_bc,
            'SegmentedModel': True,
            'bc_cache': bc_cache,
        }

        # --- Add IC residual tail (value constraint at t=0) ---
        if self.ic_weight > 0.0 and self._xic is not None:
            xic = self._xic
            yic = self.ic_target(xic)
            mc_ic = self._get_model_cache(xic, segments=segments, y=yic)
            u_ic  = self._u_from_cache(mc_ic, xic)
            r_ic  = u_ic - yic
            base['r'] = torch.cat([base['r'], self.ic_weight*r_ic.reshape(-1)])
            base.update({'model_cache_ic': mc_ic, 'n_ic': int(r_ic.numel()), '_xic': xic})
        else:
            base.update({'model_cache_ic': None, 'n_ic': 0})

        base['pde_state'] = dict(u=u0, grad=g0, hess=H0, ux=ux_val, ut=ut_val, uxx=uxx_val)
        return base

    # ---------- residual values (exact analytic input derivatives) ----------
    def pde_residual(self, x, mc):
        u0, g0, H0 = self._state_derivatives(x, mc)
        ux = g0[..., self.space_axis]
        ut = g0[..., self.time_axis]
        uxx = H0[..., self.space_axis, self.space_axis]
        return ut + u0 * ux - self.nu * uxx

    # ---------- VJP: exact analytic parameter VJP for Burgers residual ------
    def vjp(self, cache, w, out_dim=None, **kw):
        w = w.reshape(-1)
        n_pde = cache['n_pde']; n_bc = cache.get('n_bc', 0); n_ic = cache.get('n_ic', 0)
        w_pde = w[:n_pde]
        mc = cache['model_cache_pde']; B, O = cache['x'].size(0), mc['O']
        w_pde = w_pde.view(B, O)
        Nx = self._Nx()
        pde_state = cache['pde_state']

        w_ut = w_pde.new_zeros(B, O, Nx)
        w_ut[..., self.time_axis] = w_pde
        w_ux = w_pde.new_zeros(B, O, Nx)
        w_ux[..., self.space_axis] = pde_state['u'] * w_pde
        w_uxx = w_pde.new_zeros(B, O, Nx, Nx)
        w_uxx[..., self.space_axis, self.space_axis] = -self.nu * w_pde

        g_ut = self._grad_vjp(mc, w_ut[:, 0] if out_dim is not None else w_ut, out_dim)
        g_u = self._u_vjp(mc, pde_state['ux'] * w_pde, out_dim)
        g_ux = self._grad_vjp(mc, w_ux[:, 0] if out_dim is not None else w_ux, out_dim)
        g_uxx = self._hess_vjp(mc, w_uxx[:, 0] if out_dim is not None else w_uxx, out_dim)

        g_total = self.pde_weight * (g_ut + g_u + g_ux + g_uxx)

        # BC (periodic) and IC tails
        if n_bc>0 and self.bc is not None and self.bc_weight!=0.0:
            bc_cache = cache['bc_cache']
            w_bc = w[n_pde:n_pde+n_bc].view(-1, bc_cache['O'])
            g_total = g_total + self.bc_weight * (
                self._u_vjp(bc_cache['mc_L'], w_bc, out_dim)
                - self._u_vjp(bc_cache['mc_R'], w_bc, out_dim)
            )
        if n_ic>0 and self.ic_weight!=0.0:
            w_ic = w[-n_ic:].view(cache['_xic'].size(0), O)
            g_total = g_total + self.ic_weight * self._u_vjp(cache['model_cache_ic'], w_ic, out_dim)
        return g_total

    # ---------- JVP: exact analytic parameter JVP for Burgers residual ------
    def jvp(self, cache, v, out_dim=None, **kw):
        mc = cache['model_cache_pde']; B, O = cache['x'].size(0), mc['O']
        Nx = self._Nx()
        O_proc = 1 if out_dim is not None else O
        pde_state = cache['pde_state']

        J_u = self._as_bo(self._u_jvp(mc, v, out_dim), B, O_proc)
        J_g = self._as_bon(self._grad_jvp(mc, v, out_dim), B, O_proc, Nx)
        J_H = self._as_bonn(self._hess_jvp(mc, v, out_dim), B, O_proc, Nx)

        if out_dim is None:
            u = pde_state['u']
            ux = pde_state['ux']
        else:
            o = int(out_dim)
            u = pde_state['u'][:, o:o+1]
            ux = pde_state['ux'][:, o:o+1]
        J_ut = J_g[..., self.time_axis]
        J_ux = J_g[..., self.space_axis]
        J_uxx = J_H[..., self.space_axis, self.space_axis]

        j_pde = self.pde_weight * (J_ut + J_u * ux + u * J_ux - self.nu * J_uxx)

        n_bc = cache.get('n_bc', 0); n_ic = cache.get('n_ic', 0)
        tails = []
        if n_bc>0 and self.bc is not None and self.bc_weight!=0.0:
            bc_cache = cache['bc_cache']
            j_bc = self._u_jvp(bc_cache['mc_L'], v, out_dim) - self._u_jvp(bc_cache['mc_R'], v, out_dim)
            tails.append(self.bc_weight * j_bc.reshape(-1))
        if n_ic>0 and self.ic_weight!=0.0:
            tails.append(self.ic_weight * self._u_jvp(cache['model_cache_ic'], v, out_dim).reshape(-1))
        return torch.cat([j_pde.reshape(-1)] + tails).view(1,-1) if tails else j_pde.reshape(1,-1)

    # ---------- exact JTJ via explicit J build (small P path is fine) -------
    def _explicit_J(self, cache):
        P = self.num_parameters()
        R = cache['n_pde'] + cache['n_bc'] + cache['n_ic']
        dev = self._param_device()
        J = torch.empty(R, P, device=dev, dtype=self.dtype)
        eyeP = torch.eye(P, device=dev, dtype=self.dtype)
        for i in range(P):
            J[:, i] = self.jvp(cache, eyeP[i], out_dim=None).reshape(-1)
        return J

    def diag(self, cache, out_dim=None, **kw):
        J = self._explicit_J(cache); return (J*J).sum(dim=0)

    def dense(self, cache, out_dim=None, **kw):
        J = self._explicit_J(cache); return J.T @ J

# --------------------------- training setup ---------------------------------
def burgers_factory(_optim):
    provider = Burgers1D_TimePeriodic(
        seg_adapt,
        nu=NU,                    # viscosity
        n_collocation=N_COLLOCATION,
        bc=PeriodicBC(axis=0, lo=0.0, hi=1.0),
        n_bc=N_BC, bc_weight=BC_WEIGHT,
        ic_weight=IC_WEIGHT, n_ic=N_IC,
        pde_weight=PDE_WEIGHT,
        pin_collocation=PIN_COLL,
        pin_bc=PIN_BC,
        pin_ic=PIN_IC,
        dtype=dtype
    ).to(device)
    provider.skip_jac_sanity = SKIP_JAC_SANITY
    return nestynet.optimizer.ResidualsModule(providers=[provider], dataloader=None, device=device)

params = list(model.parameters())
cfg    = LMConfig(
    verbose=False,
    iter_info=PRINT_EVERY,
    max_iter=MAX_EPOCHS,
    LM_strategy="direct_solve",
    chisq_tol=1e-12,
    max_lam_at_cap_rejects=240,
    use_rho_with_marquardt=True,
    rho_hi=0.6,
    rho_lo=0.1,
)
print(
    f"[Burgers] nu={NU}, coll={N_COLLOCATION}, n_bc={N_BC}, n_ic={N_IC}, "
    f"w_pde={PDE_WEIGHT}, w_bc={BC_WEIGHT}, w_ic={IC_WEIGHT}, "
    f"epochs={MAX_EPOCHS}, warmup_epochs={WARMUP_EPOCHS}, segments={num_segments}, "
    f"pin(coll/bc/ic)=({int(PIN_COLL)}/{int(PIN_BC)}/{int(PIN_IC)}), "
    f"skip_jac_sanity={int(SKIP_JAC_SANITY)}"
)

# ---------------------- stage 1: IC warmup fit ------------------------------
if WARMUP_EPOCHS > 0:
    xw = torch.linspace(0.0, 1.0, WARMUP_POINTS, device=device, dtype=dtype).unsqueeze(1)
    tw = torch.zeros_like(xw)
    xtw = torch.cat([xw, tw], dim=1)
    yw = torch.sin(2*math.pi*xw)

    warm_loader = DataLoader(TensorDataset(xtw, yw), batch_size=WARMUP_POINTS, shuffle=False)
    warm_adapt = nestynet.adaptors.SegmentedAdaptor(model, segments=torch.arange(num_segments, device=device))
    warm_adapt.skip_jac_sanity = SKIP_JAC_SANITY

    def warmup_factory(_optim):
        return nestynet.optimizer.ResidualsModule(providers=[warm_adapt], dataloader=warm_loader, device=device)

    warm_cfg = LMConfig(verbose=False, iter_info=max(1, WARMUP_EPOCHS // 5), max_iter=WARMUP_EPOCHS)
    warm_optim = Predictive_LM_Optimizer(params, [warmup_factory], cfg=warm_cfg)
    for epoch in range(WARMUP_EPOCHS):
        loss_w, _ = warm_optim.step()
        if epoch % max(1, WARMUP_EPOCHS // 5) == 0:
            print(f"[warmup] {epoch:5d}  χ² = {loss_w:.3e}")
        if warm_optim.state['halt']:
            break

# ---------------------- stage 2: PDE + BC + IC ------------------------------
optim  = Predictive_LM_Optimizer(params, [burgers_factory], cfg=cfg)
for epoch in range(MAX_EPOCHS):
    loss, _ = optim.step()
    if epoch % PRINT_EVERY == 0:
        print(f"[pde]    {epoch:5d}  χ² = {loss:.3e}")
    if optim.state['halt']:
        break

# ------------------------------ evaluation ----------------------------------
with torch.no_grad():
    # IC fit quality
    Bx = 400
    x_line = torch.linspace(0.0, 1.0, Bx, device=device, dtype=dtype).unsqueeze(1)
    t0 = torch.zeros_like(x_line)
    xt0 = torch.cat([x_line, t0], dim=1)
    u_pred0 = seg_adapt.forward(xt0)
    u_true0 = torch.sin(2*math.pi*x_line)
    l2 = torch.sqrt(torch.mean((u_pred0 - u_true0)**2)).item()
    linf = torch.max(torch.abs(u_pred0 - u_true0)).item()
    print(f"[IC] L2(u - u0) = {l2:.3e},  Linf = {linf:.3e}")

    # Snapshots at later times
    def pred_at(t_value):
        tcol = torch.full_like(x_line, float(t_value))
        return seg_adapt.forward(torch.cat([x_line, tcol], dim=1))

    u_t025 = pred_at(0.25)
    u_t050 = pred_at(0.50)
    u_t075 = pred_at(0.75)
    per025 = torch.mean(torch.abs(u_t025[0:1] - u_t025[-1:])).item()
    per050 = torch.mean(torch.abs(u_t050[0:1] - u_t050[-1:])).item()
    per075 = torch.mean(torch.abs(u_t075[0:1] - u_t075[-1:])).item()
    print(f"[Periodic] |u(0,t)-u(1,t)| at t=0.25/0.50/0.75 = {per025:.3e}, {per050:.3e}, {per075:.3e}")

# ------------------------------ plots ---------------------------------------
# Snapshot curves
fig, ax = plt.subplots(figsize=(7,4))
ax.plot(x_line.squeeze(1).cpu().numpy(), u_true0.squeeze(1).cpu().numpy(), label='IC  sin(2πx)', linewidth=2)
ax.plot(x_line.squeeze(1).cpu().numpy(), u_pred0.squeeze(1).cpu().numpy(), '--', label='model t=0', linewidth=2)
ax.plot(x_line.squeeze(1).cpu().numpy(), u_t025.squeeze(1).cpu().numpy(), ':',  label='model t=0.25', linewidth=2)
ax.plot(x_line.squeeze(1).cpu().numpy(), u_t050.squeeze(1).cpu().numpy(), '-.', label='model t=0.50', linewidth=2)
ax.plot(x_line.squeeze(1).cpu().numpy(), u_t075.squeeze(1).cpu().numpy(), '-',  label='model t=0.75', linewidth=1.5, alpha=0.9)
ax.set_xlabel("x"); ax.set_ylabel("u(x,t)")
ax.legend(); ax.grid(True, alpha=0.3)
out1 = os.path.join(os.path.dirname(__file__), "burgers_solution.png")
fig.tight_layout(); fig.savefig(out1, dpi=150)
print(f"Saved: {out1}")

# ---------- figure 2: PDE residual on a dense grid (exact analytic derivs) --
with torch.no_grad():
    provider = optim.residual_modules[0].providers[0]
    nu  = provider.nu
    sA  = provider.space_axis
    tA  = provider.time_axis

    Bx, Bt = 200, 100
    xg = torch.linspace(0.0, 1.0, Bx, device=device, dtype=dtype)
    tg = torch.linspace(0.0, 1.0, Bt, device=device, dtype=dtype)
    X, T = torch.meshgrid(xg, tg, indexing='ij')
    xt = torch.stack([X.reshape(-1), T.reshape(-1)], dim=1)  # [Bx*Bt, 2]

    u0 = seg_adapt.forward(xt)
    grad = seg_adapt.base_model.grad(xt)
    hess = seg_adapt.base_model.grad_grad(xt)
    if grad.ndim == 2:
        grad = grad.unsqueeze(1)
    if hess.ndim == 3:
        hess = hess.unsqueeze(1)
    ux = grad[..., sA]
    ut = grad[..., tA]
    uxx = hess[..., sA, sA]

    r_dense = ut + u0*ux - nu*uxx
    r_abs = r_dense.abs()
    print(
        "[Residual] mean|r|={:.3e}, p95|r|={:.3e}, max|r|={:.3e}".format(
            r_abs.mean().item(),
            torch.quantile(r_abs.reshape(-1), 0.95).item(),
            r_abs.max().item(),
        )
    )
    R = r_dense.view(Bx, Bt, -1)[..., 0].abs().cpu().numpy()

fig2, ax2 = plt.subplots(figsize=(7,3))
im = ax2.imshow(R.T, origin='lower', aspect='auto', extent=[0,1,0,1])
ax2.set_xlabel("x"); ax2.set_ylabel("t"); ax2.set_title("|PDE residual|")
fig2.colorbar(im, ax=ax2, shrink=0.85)
out2 = os.path.join(os.path.dirname(__file__), "burgers_residual.png")
fig2.tight_layout(); fig2.savefig(out2, dpi=150)
print(f"Saved: {out2}")
