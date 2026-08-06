# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

import math
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

import numpy as np
import torch
from torch.nn.utils import parameters_to_vector, vector_to_parameters

import nestynet
from nestynet.default_setup import dtype, initialize_environment
from nestynet.optimizer import LMConfig, Predictive_LM_Optimizer

prng_global = initialize_environment(seed=42)


def configure_runtime_caches():
    cache_root = os.path.join(os.path.dirname(__file__), ".runtime_cache")
    mpl_dir = os.path.join(cache_root, "mpl")
    xdg_dir = os.path.join(cache_root, "xdg")
    os.makedirs(mpl_dir, exist_ok=True)
    os.makedirs(xdg_dir, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", mpl_dir)
    os.environ.setdefault("XDG_CACHE_HOME", xdg_dir)


configure_runtime_caches()

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
torch.set_default_dtype(dtype)

# ---- problem setup -----------------------------------------------------------
X_MIN, X_MAX, T_MAX = -3.0, 3.0, 1.0
X0, SIGMA0 = 1.5, 0.3
ALPHA = 1.0                 # 0.0 -> u_t=0; set to e.g. 1.0 for u_t + u = 0
PDE_WEIGHT, IC_WEIGHT, BC_WEIGHT = 0.1, 10.0, 0.0
num_segments, Gmodel_scale = 40, 0.1
Nout_size, Nxvars = 1, 2

def ic_sampler(n, Nx, device, dt):
    x = torch.rand(n, device=device, dtype=dt)*(X_MAX-X_MIN)+X_MIN
    t = torch.rand(n, device=device, dtype=dt)*T_MAX
    return torch.stack([x,t],1)

# ---- model -------------------------------------------------------------------
model = nestynet.nets.NestyNet_Model('G_Model', Nout_size, Nxvars, num_segments, Gmodel_scale, dtype, device).to(device).to(dtype)

# ---- adaptor -----------------------------------------------------------------
class IC_HelloWorld_SegmentedAdaptor(nestynet.adaptors.PDESegmentedAdaptor):
    def __init__(self, kernel, alpha=0.0, ic_weight=1.0, n_ic=512,
                 pin_collocation=True, pin_ic=True, eps_ic_time=1e-3, **kw):
        super().__init__(kernel, **kw)
        self.model = getattr(kernel, "model", kernel)
        self.base_model = getattr(self.model, getattr(self.model, "model_attr_name", ""), self.model)
        self.alpha = float(alpha)
        self.ic_weight=float(ic_weight)
        self.n_ic=int(n_ic)
        self.pin_collocation = bool(pin_collocation)
        self.pin_ic = bool(pin_ic)
        self.eps_ic_time = float(eps_ic_time)
        self._xic=None
        self._ensure_global_map()
    def _as_B1(self,t):
        if t.dim()==1: return t.unsqueeze(1)
        if t.dim()==2 and t.size(1)==1: return t
        return t
    def _coerce_grad(self,G):
        if G.dim()==3: return G
        if G.dim()==2: return G.unsqueeze(1)
        raise RuntimeError(f"bad grad shape {tuple(G.shape)}")
    def initial_condition(self, x_ic):
        x=x_ic[:,0:1]; norm=1.0/math.sqrt(2*math.pi*SIGMA0**2); return norm*torch.exp(-0.5*((x-X0)/SIGMA0)**2)
    def prepare_epoch(self, epoch:int, *, device):
        # We **pin** the PDE collocation set to avoid stochastic ρ‑mismatch
        self._ensure_global_map()
        if (not self.pin_collocation) or (getattr(self, "_x", None) is None):
            self._x = self._sample_x(self.n_collocation, device)  # uses self.sampler if provided
        # IC points: half at t=0, half at ε so time columns are observable when alpha=0
        # Pin them as well unless pin_ic=False.
        if (getattr(self, "_xic", None) is None) or (not self.pin_ic):
            x = torch.rand(self.n_ic, device=device, dtype=self.dtype)*(X_MAX-X_MIN)+X_MIN
            t = torch.zeros(self.n_ic, device=device, dtype=self.dtype)
            if self.eps_ic_time > 0.0 and self.n_ic >= 2:
                t[self.n_ic//2:] = self.eps_ic_time
            self._xic = torch.stack([x,t],1)
        # No BCs in this hello‑world
        self._xbc = None
    def pde_residual(self, x, mc):
        bm=self.base_model
        grad = bm.grad_from_cache(mc) if hasattr(bm,'grad_from_cache') else bm.grad(x)
        du_dt = grad[:,:,1]
        u = mc['f'] if (isinstance(mc,dict) and ('f'in mc)) else self.Kern.forward(x)
        return du_dt + self.alpha*self._as_B1(u)
    def build_cache(self, data=None, segments=None, **kw):
        x=self._x; mc_pde=self._get_model_cache(x, segments=segments); r_pde=self.pde_residual(x, mc_pde)
        Bp, Op = x.size(0), mc_pde['O']; y_pde=torch.zeros(Bp, Op, device=x.device, dtype=x.dtype)
        r_list=[self.pde_weight*r_pde.reshape(-1)]
        out={'x':x,'y':y_pde,'model_cache_pde':mc_pde,'S':mc_pde['S'],'Pseg':mc_pde['Pseg'],'O':mc_pde['O'],'SegmentedModel':True,'n_pde':r_pde.numel(),'n_bc':0}
        if self.ic_weight>0.0 and self._xic is not None:
            xic=self._xic; yic=self.initial_condition(xic); mc_ic=self._get_model_cache(xic, segments=segments, y=yic)
            u_ic=self.Kern.forward(xic); r_ic=yic-u_ic
            r_list.append(self.ic_weight*r_ic.reshape(-1)); out['model_cache_ic']=mc_ic; out['n_ic']=r_ic.numel()
        else: out['n_ic']=0
        out['r']=torch.cat(r_list,0); return out
    def jvp(self, cache, v, out_dim=None):
        get=self.Kern._get; mc_pde=cache['model_cache_pde']
        jg=self._coerce_grad(get('grad_analytic_jvp_from_cache')(mc_pde, v, out_dim))
        ju=self._as_B1(get('analytic_jvp_from_cache')(mc_pde, v, out_dim))
        g=self.pde_weight*(jg[...,1] + self.alpha*ju)
        if cache.get('n_ic',0)>0:
            mc_ic=cache['model_cache_ic']; j_ic=self._as_B1(get('analytic_jvp_from_cache')(mc_ic, v, out_dim))
            g=torch.cat([g, - self.ic_weight*j_ic],0)
        return g
    def vjp(self, cache, w, out_dim=None):
        if w is None:
            P=int(self.num_parameters()); dev=cache['x'].device; dt=cache['x'].dtype
            return torch.zeros(1,P,device=dev,dtype=dt)
        get=self.Kern._get; mc_pde=cache['model_cache_pde']; Bp,Op,n_pde,Bb,Ob,n_bc=self._pde_bc_counts(cache)
        flat=w.reshape(-1); off=0; g_total=0
        wp=flat[off:off+n_pde]; off+=n_pde
        w_pde = wp.view(Bp,Op) if (out_dim is None or Op==1) else wp.view(Bp,1)
        if out_dim is None:
            V=torch.zeros(Bp,Op,self._Nx(), device=mc_pde['x'].device, dtype=mc_pde['x'].dtype); V[...,1]=w_pde
        else:
            V=torch.zeros(Bp,self._Nx(), device=mc_pde['x'].device, dtype=mc_pde['x'].dtype); V[...,1]=w_pde.squeeze(1)
        g_grad=get('grad_analytic_vjp_from_cache')(mc_pde,V,out_dim)
        g_fwd =get('analytic_vjp_from_cache')(mc_pde, self.alpha*(w_pde if out_dim is None else w_pde.squeeze(1)), out_dim)
        g_total=self.pde_weight*(g_grad+g_fwd)
        n_ic=cache.get('n_ic',0)
        if n_ic:
            Bic=n_ic//max(1,Op); wi=flat[off:off+n_ic]
            w_ic = wi.view(Bic,Op) if (out_dim is None or Op==1) else wi.view(Bic,1)
            mc_ic=cache['model_cache_ic']
            g_ic =get('analytic_vjp_from_cache')(mc_ic, - self.ic_weight*(w_ic if out_dim is None else w_ic.squeeze(1)), out_dim)
            g_total=g_total+g_ic
        return g_total if g_total.dim()==2 else g_total.unsqueeze(0)
    def residuals_lm(self,_p,model_fn,data,track_grad=False):
        cache=self.build_cache(data=None, segments=self.segments); r=cache['r']; return r if track_grad else r.detach()
    def diag(self, cache, out_dim=None):  return self._diag_by_jvp(cache, out_dim)
    def dense(self, cache, out_dim=None): return self._dense_by_jvp(cache, out_dim)

    # # ---------- fast GN curvature for r_pde = u_t + α u and r_ic = y - u ----------
    # def _BxP(self, J):
    #     # Collapse (B,1,P) → (B,P) and leave (B,P) unchanged.
    #     if J.dim()==3 and J.size(1)==1: return J[:,0,:]
    #     if J.dim()==2: return J
    #     raise RuntimeError(f"Bad jacobian shape {tuple(J.shape)}; expected (B,P) or (B,1,P).")

    # def _get_jacobians(self, cache, out_dim=None):
    #     """
    #     Returns:
    #         Jt_pde : (Bp, P)  Jacobian of u_t at PDE points
    #         Ju_pde : (Bp, P)  Jacobian of u    at PDE points
    #         Ju_ic  : (Bi, P)  Jacobian of u    at IC points (or None if no IC)
    #     """
    #     get   = self.Kern._get
    #     mc_pd = cache['model_cache_pde']

    #     # J_u at PDE points
    #     Ju_pd = self._BxP(get('analytic_jacobian_from_cache')(mc_pd, out_dim))

    #     # J_{u_t} at PDE points (take time column of the gradient Jacobian)
    #     try:
    #         GJ = get('grad_analytic_jacobian_from_cache')(mc_pd, out_dim)  # (B,1,Nx,P) or (B,Nx,P)
    #         if GJ.dim()==4: GJ = GJ[:,0,:,:]                                # → (B,Nx,P)
    #         T_COL = 1  # inputs are [x,t]
    #         Jt_pd = GJ[:, T_COL, :]                                         # (B,P)
    #     except Exception:
    #         # Fallback: use mat-free assembly if the explicit gradient-Jacobian is unavailable.
    #         return None, None, None

    #     # J_u at IC points (if any)
    #     Ju_ic = None
    #     if cache.get('n_ic',0)>0 and ('model_cache_ic' in cache):
    #         Ju_ic = self._BxP(get('analytic_jacobian_from_cache')(cache['model_cache_ic'], out_dim))

    #     return Jt_pd, Ju_pd, Ju_ic

    # def diag(self, cache, out_dim=None):
    #     got = self._get_jacobians(cache, out_dim)
    #     if got==(None,None,None):
    #         return self._diag_by_jvp(cache, out_dim)  # safe fallback
    #     Jt, Ju, Ju_ic = got
    #     dt = Jt.dtype; dev = Jt.device
    #     a  = self.alpha
    #     wP, wI = float(self.pde_weight), float(self.ic_weight)

    #     # diag(AᵀB) == columnwise dot(A,B)
    #     d_pde  = (Jt*Jt).sum(0) + 2.0*a*(Jt*Ju).sum(0) + (a*a)*(Ju*Ju).sum(0)
    #     d_pde *= (wP*wP)
    #     d_ic   = torch.zeros_like(d_pde, device=dev, dtype=dt)
    #     if Ju_ic is not None:
    #         d_ic = (Ju_ic*Ju_ic).sum(0) * (wI*wI)
    #     return d_pde + d_ic

    # def dense(self, cache, out_dim=None):
    #     got = self._get_jacobians(cache, out_dim)
    #     if got==(None,None,None):
    #         return self._dense_by_jvp(cache, out_dim)  # safe fallback
    #     Jt, Ju, Ju_ic = got
    #     a  = self.alpha
    #     wP, wI = float(self.pde_weight), float(self.ic_weight)

    #     # H_pde = (JtᵀJt) + α(JtᵀJu + JuᵀJt) + α²(JuᵀJu)
    #     H = (Jt.T @ Jt)
    #     H = H + a*(Jt.T @ Ju + Ju.T @ Jt)
    #     H = H + (a*a)*(Ju.T @ Ju)
    #     H = (wP*wP)*H

    #     # IC block: J_u at IC points (sign cancels in JᵀJ)
    #     if Ju_ic is not None:
    #         H = H + (wI*wI)*(Ju_ic.T @ Ju_ic)
    #     # (Bc block not present in this hello-world)
    #     # Optional tiny symmetrization for numerical noise:
    #     # H = 0.5*(H + H.T)
    #     return H


# ---- mapping helpers & diagnostics ------------------------------------------
def _ostp_tsop_maps(provider):
    idx=provider._ensure_global_map()
    if idx is None: raise RuntimeError("Global map unavailable; call prepare_epoch(...) first.")
    dev=next(provider.parameters()).device
    idx=idx.to(device=dev, dtype=torch.long); inv=torch.argsort(idx, stable=True); return idx, inv
def tsop_to_ostp(provider, v_tsop): idx,_=_ostp_tsop_maps(provider); return v_tsop[idx]
def ostp_to_tsop(provider, v_ostp): _,inv=_ostp_tsop_maps(provider); return v_ostp[inv]

def check_provider_consistency(provider, cache, device, dtype, try_explicit=False):
    H_chk=provider.dense(cache); H2=H_chk.sum(dim=0) if H_chk.dim()==3 else H_chk; P=H2.size(0)
    v=torch.randn(P,1,device=device,dtype=dtype); w=torch.randn(cache['r'].numel(),1,device=device,dtype=dtype)
    Jv=provider.jvp(cache,v); JTw=provider.vjp(cache,w); lhs=float(Jv.view(-1)@w.view(-1)); rhs=float(v.view(-1)@JTw.view(-1))
    adj_err=abs(lhs-rhs)/(1+abs(lhs))
    Hv=provider.dense(cache)@v.view(-1); g=provider.vjp(cache,provider.jvp(cache,v)).view(-1)
    gram_err=torch.norm(Hv-g).item()/(1+torch.norm(Hv).item())
    H=provider.dense(cache); H2=H.sum(dim=0) if H.dim()==3 else H; sym_err=torch.norm(H2-H2.T).item()/(1+torch.norm(H2).item())
    n_pde=cache.get('n_pde',0); n_bc=cache.get('n_bc',0); n_ic=cache.get('n_ic',0)
    print(f"[Cache] r={cache['r'].numel()}, n_pde={n_pde}, n_bc={n_bc}, n_ic={n_ic}, sum={n_pde+n_bc+n_ic}")
    print(f"[Checks] adj={adj_err:.2e}, gram={gram_err:.2e}, sym={sym_err:.2e}")

def probe_lm_step_frozen(provider, segments, lam, params_list, device, dtype):
    provider.prepare_epoch(epoch=0, device=device); cache=provider.build_cache(data=None, segments=segments)
    x_freeze=cache['x']; old=provider.sampler; provider.sampler=lambda n,Nx,dev,dt: x_freeze
    r0=cache['r'].detach(); f0=float(r0.dot(r0))
    plist=[p for p in params_list if p.requires_grad]; H_chk=provider.dense(cache); H2=H_chk.sum(dim=0) if H_chk.dim()==3 else H_chk
    g_ostp=provider.vjp(cache, r0.view(-1,1)).view(-1).contiguous(); H_ostp=H2 + lam*torch.eye(H2.size(0), device=device, dtype=dtype)
    with torch.no_grad():
        delta_ostp=torch.linalg.solve(H_ostp, -g_ostp).view(-1).contiguous()
        Jv=provider.jvp(cache, delta_ostp.view(-1,1)).view(-1); r_lin=r0+Jv; f_pred=float(r_lin.dot(r_lin)); pred_dec=f0-f_pred
        theta0=parameters_to_vector(plist).detach().to(device=device,dtype=dtype).view(-1)
        delta_tsop=ostp_to_tsop(provider, delta_ostp).to(device=device,dtype=dtype).view(-1)
        vec=(theta0+delta_tsop).contiguous().view(-1); vector_to_parameters(vec, plist)
        cache_new=provider.build_cache(data=None, segments=segments); r_new=cache_new['r'].detach(); f_new=float(r_new.dot(r_new))
        vector_to_parameters(theta0, plist)
    provider.sampler=old; rho=(f0-f_new)/(pred_dec if pred_dec!=0.0 else 1.0)
    print(f"[ρ‑probe] f0={f0:.3e}  f_pred={f_pred:.3e}  f_new={f_new:.3e}  pred_dec={pred_dec:.3e}  rho={rho:.3f}  ||Δ||={float(delta_ostp.norm()):.3e}")

def mapping_fd_check(provider, segments, params_list, device, dtype, name, eps=1e-6):
    provider.prepare_epoch(epoch=0, device=device); cache0=provider.build_cache(data=None, segments=segments)
    x_freeze=cache0['x']; old=provider.sampler; provider.sampler=lambda n,Nx,dev,dt: x_freeze
    try:
        r0=cache0['r'].detach(); plist=[p for p in params_list if p.requires_grad]; P=parameters_to_vector(plist).numel()
        v_tsop=torch.randn(P,1,device=device,dtype=dtype); v_ostp=tsop_to_ostp(provider, v_tsop.view(-1)).view(-1,1)
        Jv=provider.jvp(cache0, v_ostp).view(-1).detach(); theta0=parameters_to_vector(plist).detach().clone()
        vector_to_parameters((theta0 + eps*v_tsop.view(-1)).contiguous(), plist); cache1=provider.build_cache(data=None, segments=segments); r1=cache1['r'].detach()
        vector_to_parameters(theta0, plist); fd=(r1-r0)/eps; err=torch.norm(fd-Jv)/(1+torch.norm(Jv))
        print(f"[mapping] {name}: FD vs Jv rel.err = {float(err):.3e}"); return float(err)
    finally:
        provider.sampler=old

# ---- simple sanity: do PDE/IC RMS change across prepare_epoch? --------------
def _rms_blocks_from_cache(cache):
    r = cache['r'].detach()
    n_pde = cache.get('n_pde', 0); n_ic = cache.get('n_ic', 0)
    r_pde = r[:n_pde] if n_pde else r.new_zeros(1)
    r_ic  = r[n_pde:n_pde+n_ic] if n_ic else r.new_zeros(1)
    rp = float((r_pde.pow(2).mean()).sqrt())
    ri = float((r_ic.pow(2).mean()).sqrt())
    return rp, ri

def sanity_ic_pinning(provider, segments, device, dtype):
    cache1 = provider.build_cache(data=None, segments=segments)
    rp1, ri1 = _rms_blocks_from_cache(cache1)
    provider.prepare_epoch(epoch=0, device=device)  # should NOT change pinned sets
    cache2 = provider.build_cache(data=None, segments=segments)
    rp2, ri2 = _rms_blocks_from_cache(cache2)
    print(f"[sanity] RMS_PDE: {rp1:.3e} -> {rp2:.3e} | RMS_IC: {ri1:.3e} -> {ri2:.3e}")
    if abs(ri2-ri1)/(1.0+ri1) > 1e-6:
        print("[sanity] WARNING: IC changed across prepare_epoch (resampled).")
    else:
        print("[sanity] IC pinned OK (unchanged across prepare_epoch).")

# ---- factory ----------------------------------------------------------------
params = list(model.parameters())
def ic_factory(_optim):
    adapt = nestynet.adaptors.SegmentedAdaptor(model, segments=torch.arange(num_segments, device=device))
    provider = IC_HelloWorld_SegmentedAdaptor(
        adapt, alpha=ALPHA, n_collocation=2048, n_ic=512, pin_collocation=True, pin_ic=True, eps_ic_time=1e-3,
        pde_weight=PDE_WEIGHT, ic_weight=IC_WEIGHT, bc_weight=BC_WEIGHT,
        sampler=ic_sampler, dtype=dtype
    ).to(device)
    provider.prepare_epoch(epoch=0, device=device); segs=torch.arange(num_segments, device=device)
    cache=provider.build_cache(data=None, segments=segs)
    # sanity: pinned sets should keep RMS fixed across prepare_epoch calls
    sanity_ic_pinning(provider, segs, device, dtype)
    check_provider_consistency(provider, cache, device, dtype)
    err_model=mapping_fd_check(provider, segs, params, device, dtype, "optimizer params (model.parameters())")
    print(f"[mapping] err: {err_model:.3e}"); probe_lm_step_frozen(provider, segs, lam=1.0, params_list=params, device=device, dtype=dtype)
    H_chk=provider.dense(cache); H2=H_chk.sum(dim=0) if H_chk.dim()==3 else H_chk
    P_provider=H2.size(0); P_params=parameters_to_vector([p for p in params if p.requires_grad]).numel()
    print(f"[param sizes] provider P={P_provider}, params P={P_params}"); assert P_provider==P_params
    return nestynet.optimizer.ResidualsModule(providers=[provider], dataloader=None, device=device)

# ---- optimizer ---------------------------------------------------------------
cfg = LMConfig(verbose=False, iter_info=1, max_iter=100, LM_strategy='direct_solve',
               chisq_tol=1e-9, use_rho_with_marquardt=False)
optim = Predictive_LM_Optimizer(params, [ic_factory], cfg=cfg)

print("\n" + "="*70); print(f"IC Hello‑World: u_t + alpha u = 0  (alpha={ALPHA})"); print("="*70)
print(f"Domain: x ∈ [{X_MIN},{X_MAX}], t ∈ [0,{T_MAX}]  |  Weights: PDE={PDE_WEIGHT}, IC={IC_WEIGHT}, BC={BC_WEIGHT}")
print(f"Model: segments={num_segments}, params={sum(p.numel() for p in model.parameters())}")

for epoch in range(cfg.max_iter):
    loss,_=optim.step()
    if epoch%50==0: print(f"{epoch:5d}  χ² = {loss:.3e}")
    if optim.state.get('halt'): print(f"Training halted at epoch {epoch}"); break

print("Training complete.")

# ---- evaluation & plots ------------------------------------------------------
with torch.no_grad():
    nx_plot, nt_plot = 200, 100
    x_vals=torch.linspace(X_MIN,X_MAX,nx_plot,device=device,dtype=dtype)
    t_vals=torch.linspace(0,T_MAX,nt_plot,device=device,dtype=dtype)
    Xg,Tg=torch.meshgrid(x_vals,t_vals,indexing='ij'); xt=torch.stack([Xg.reshape(-1),Tg.reshape(-1)],1)
    u_pred=model(xt).reshape(nx_plot,nt_plot)
    x_cpu=Xg.cpu().numpy(); t_cpu=Tg.cpu().numpy(); u_cpu=u_pred.cpu().numpy()
    # analytic
    def u0(x): return (1.0/math.sqrt(2*math.pi*SIGMA0**2))*np.exp(-0.5*((x-X0)/SIGMA0)**2)
    u_true=np.zeros_like(u_cpu)
    for j in range(nt_plot):
        u_true[:,j]=u0(x_cpu[:,j])*(np.exp(-ALPHA*t_cpu[0,j]) if ALPHA!=0.0 else 1.0)
    l2=float(np.sqrt(np.mean((u_cpu-u_true)**2))); linf=float(np.max(np.abs(u_cpu-u_true)))
    print(f"L2(u - u*) = {l2:.3e},  Linf(u - u*) = {linf:.3e}")

fig1,ax1=plt.subplots(figsize=(10,5))
c=ax1.contourf(t_cpu, x_cpu, u_cpu, levels=30, cmap='viridis'); ax1.set_xlabel('t'); ax1.set_ylabel('x')
ax1.set_title(f'u(x,t) learned  (alpha={ALPHA})'); fig1.colorbar(c, ax=ax1, label='u')
out1=os.path.join(os.path.dirname(__file__), "ic_helloworld_heatmap.png"); fig1.tight_layout(); fig1.savefig(out1,dpi=150); print(f"Saved: {out1}")

fig2,axs=plt.subplots(1,3,figsize=(14,4))
for k,(lbl,frac) in enumerate([("t=0",0.0),("t=0.5T",0.5),("t=T",1.0)]):
    j=int(frac*(nt_plot-1)); axs[k].plot(x_cpu[:,j], u_cpu[:,j], label='model', linewidth=2)
    axs[k].plot(x_cpu[:,j], u_true[:,j], '--', label='analytic', linewidth=2)
    axs[k].set_title(lbl); axs[k].grid(alpha=0.3); axs[k].set_xlabel('x')
axs[0].legend(); out2=os.path.join(os.path.dirname(__file__), "ic_helloworld_slices.png"); fig2.tight_layout(); fig2.savefig(out2,dpi=150); print(f"Saved: {out2}")
