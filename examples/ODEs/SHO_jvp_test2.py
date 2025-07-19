#!/usr/bin/env python3
# analytic LM demonstration with a symplectic time-conveyor
import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))


import math, torch
from torch.utils.data import DataLoader, TensorDataset

import nestynet
from nestynet.adaptors import LAProvider, SegmentedAdaptor, SequentialSegmentedAdaptor
from nestynet.adaptors.advanced_adaptors import provider_offset
from nestynet.optimizer import Predictive_LM_Optimizer, LMConfig, ResidualsModule
from nestynet.adaptors.param_order import ostp_to_tsop, tsop_to_ostp

torch.set_default_dtype(torch.float64)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# 0. constants
k_true = 4.0
dt     = 1e-2

num_segments = 2
# ══════════════════════════════════ 1 · SEGMENTED Φ ═══════════════════════════
net = nestynet.nets.NestyNet_Model(
        "G_Model",          # two-layer Gaussian basis network shipped with NestyNet
        Nout_size    = 1,
        Nx_size      = 1,
        num_segments = num_segments,
        model_scale  = 0.1,
        dtype        = torch.float64,
        device       = device).to(device)

pot = SegmentedAdaptor(net, segments=torch.arange(num_segments))   # (x,y) → Φ


class LeapfrogStepAdaptor(torch.nn.Module, LAProvider):
    def __init__(self, pot: SegmentedAdaptor, h: float, *, trainable=True):
        super().__init__()
        
        self.pot, self.h = pot, h
        self.trainable = trainable

    # parameter interface
    def num_parameters(self):          return self.pot.num_parameters() if self.trainable else 0
    def parameters(self, *a, **k):     return self.pot.parameters(*a, **k) if self.trainable else ()
    def blocks(self,*a,**k):           yield from self.pot.blocks(*a, **k) if self.trainable else ()

    def named_parameters(self, *args, **kwargs):
        for n, p in self.pot.named_parameters(*args, **kwargs):
            yield "pot." + n, p          # now the full path is pot.model. ...

    def named_buffers(self, *args, **kwargs):
        for n, b in self.pot.named_buffers(*args, **kwargs):
            yield "pot." + n, b

    # ----- helpers ----------------------------------------------------
    def _acc(self, cache_or_x):                 # −∇Φ, returns (B,1)
        return -self.pot.grad(cache_or_x).squeeze(1)

    def _jac_param_acc(self, pot_cache):
        """
        Exact per-sample ∂a/∂θ     -  shape (B, 1, P)
        """
        x  = pot_cache['x']                       # (B,1)
        bm = self.pot.base_model                  # underlying G_Model

        segments = self.pot.segments
        if segments is None:                      # default: all segments
            segments = torch.arange(
                bm.num_segments, device=x.device, dtype=torch.long)

        # (B, 1, Nx=1, P)  – gradient of Φ wrt x and θ, in OSTP order
        dgrad = bm.grad_analytic_jacobian(x, segments).squeeze(1)  # (B,1,P)

        return -dgrad    # a = −∇Φ
    
    # ──────────────────────────────────────────────────
    # helper:  ∂a / ∂x   (diagonal Hessian of Φ)   (B,1,1)
    # ──────────────────────────────────────────────────
    def _hessian_x(self, cache):
        # full ∂²Φ/∂x²  comes out as  (B, 1, 1, 1) when Nx = 1
        H = -self.pot.grad_grad(cache).squeeze(1)        # (B, 1, 1) | (B, Nx, Nx)

        # keep only the diagonal – shape  (B, Nx)
        diag_H = H.diagonal(offset=0, dim1=-2, dim2=-1)  # (B, Nx)

        # wrap back to a square (B, Nx, Nx)  – for Nx = 1 → (B,1,1)
        return torch.diag_embed(diag_H)
    
    # ----- forward ----------------------------------------------------
    def forward(self, z):
        x, v = z[...,:1], z[...,1:]
        a0   = self._acc(x)                       # (B,1)
        v_h  = v + 0.5*self.h*a0
        x_n  = x + self.h*v_h
        a1   = self._acc(x_n)
        v_n  = v_h + 0.5*self.h*a1
        return torch.cat((x_n, v_n), -1)

    # ----- cache ------------------------------------------------------
    def build_cache(self, data, **kw):
        z, _ = data
        x, v = z[...,:1], z[...,1:]

        B = x.shape[0]
        y_dummy = torch.zeros(B, 1, dtype=x.dtype, device=x.device)

        # inner caches for the two force evaluations
        c0 = self.pot.build_cache((x, y_dummy), **kw)
        a0 = -self.pot.grad(c0).squeeze(1)               # (B,1)
        A0 = self._hessian_x(c0)                # (B,1,1)  via diag_embed

        v_h = v + 0.5 * self.h * a0
        x_n = x + self.h * v_h

        c1 = self.pot.build_cache((x_n, y_dummy), **kw)
        a1 = -self.pot.grad(c1).squeeze(1)
        A1 = self._hessian_x(c1)

        # ------------------------------------------------------------
        # 2.  parameter Jacobian ∂z′/∂θ  (B,2,P)
        # -----------------------------------------------------------
        h2   = 0.5 * self.h
        if self.trainable:
            J0  = self._jac_param_acc(c0)             # (B,1,P)
            J1  = self._jac_param_acc(c1)
            Jpos = (self.h * h2) * J0                 # (B,1,P)   position row
            Jvel = h2 * (J0 + J1)                     # (B,1,P)   velocity row
            Jpar = torch.cat((Jpos, Jvel), 1)         # (B,2,P)
        else:
            Jpar = z.new_empty(B, 2, 0)        
        # ----------  add to cache so Sequential adaptor finds it  ----------
        cache = dict(
            x=z,
            f=torch.cat((x_n, v_h + 0.5*self.h*a1), -1),
            v_half=v_h, A0=A0, A1=A1,
            pot0=c0, pot1=c1,
            O=2, S=1, Pseg=self.num_parameters(),
            jac=Jpar
        )
        return cache

    # ----- analytic ∂z′/∂z  (unchanged from earlier fix) ---------------
    def _state_jac(self, c):
        h, A0, A1 = self.h, c['A0'], c['A1']
        B = A0.shape[0]
        I = torch.eye(1, dtype=A0.dtype, device=A0.device).expand(B,1,1)
        dx_dx = I + 0.5*h*h*A0
        dx_dv = h*I
        dv_dx = 0.5*h*(A0 + A1 @ dx_dx)
        dv_dv = I + 0.5*h*h*A1
        return torch.cat((torch.cat((dx_dx, dx_dv),-1),
                          torch.cat((dv_dx, dv_dv),-1)), -2)

    def grad(self, c, *, out_dim=None):
        J = self._state_jac(c)              # (B , 4 , I)
        if out_dim is None:
            return J                        # (B , 4 , I)
        col = J[:, out_dim:out_dim+1]       # (B , 1 , I)   KEEP axis
        assert col.dim() == 3, col.shape
        return col

    # ----- analytic ∂z′/∂θ --------------------------------------------
    def _jacobian(self, c, *, out_dim=None):
        h2 = 0.5 * self.h
        J0 = self._jac_param_acc(c['pot0'])           # (B,1,P) -> ∂a₀/∂θ
        J1 = self._jac_param_acc(c['pot1'])           # (B,1,P) -> (∂a/∂θ)|_{x₁} (partial)
        A1 = c['A1']                                  # (B,1,1) -> (∂a/∂x)|_{x₁}

        # --- position rows:  ∂x₁/∂θ = (h²/2) * ∂a₀/∂θ --------------------
        # This is correct as-is.
        Jpos = (self.h * h2) * J0                     # (B,1,P)

        # --- velocity rows: ∂v₁/∂θ = (h/2) * (∂a₀/∂θ + d(a₁)/dθ) ----------
        # FIX: Calculate the total derivative of a₁ w.r.t θ using the chain rule.
        # d(a₁)/dθ = (∂a/∂θ)|_{x₁} + (∂a/∂x)|_{x₁} * (∂x₁/∂θ)
        J1_total = J1 + torch.einsum('bij, bjp -> bip', A1, Jpos) # (B,1,P)
        Jvel = h2 * (J0 + J1_total)                   # (B,1,P)

        # --- combine and apply residual sign convention --------------------
        J = torch.cat((Jpos, Jvel), dim=1)           # (B,4,P)

        J = -J  # Sign flip for residual convention (J_r = -J_f)
        
        if out_dim is None:
            return J
        # keep the middle “output” axis so the shape is (B, 1, P)
        return J[:, out_dim:out_dim+1]

    def jvp(self, cache, v, out_dim=None):
        """
        Analytic JVP for one leap-frog stage.

        Accepts search directions `v` of shape
            • (P,)          - parameter-space probe
            • (B,I)         - one state-space vector per batch item
            • (B,I,K)       - K state vectors per batch item (*includes*
                            the optimiser's identity block with K = O)
        and returns                      (B,O)   or   (B,O,K)
        depending on `v`.
        """
        P = self.num_parameters()   # trainable parameters in this stage
        I = 2                       # state dimension   (x,vx)

        # ---------- parameter-space direction --------------------------------
        if v.ndim == 1 and v.numel() == P:
            Jθ = self._jacobian(cache, out_dim=out_dim)   # (B,O,P) or (B,1,P)
            return (Jθ @ v).squeeze(-1)       # mat-vec   → (B,O) or (B,1)→(B,)  sign flip to match Jacobian residual definition

        # ---------- state-space directions -----------------------------------
        Jx = self.grad(cache, out_dim=out_dim)             # (B,O,I) or (B,1,I)

        if v.ndim == 2 and v.shape[1] == I:                # (B,I)
            return -torch.einsum('boi,bi->bo', Jx, v)      # (B,O) or (B,1)       sign flip because of residual convention

        if v.ndim == 3 and v.shape[1] == I:                # (B,I,K)  — generic
            return -torch.einsum('boi,bik->bok', Jx, v)    # (B,O,K) or (B,1,K)   sign flip because of residual convention

        raise ValueError(f"jvp: unexpected v.shape {v.shape}")

    def vjp(self, cache, w, out_dim=None):
        J = self._jacobian(cache, out_dim=out_dim)

        if out_dim is not None:
            w = w if w.ndim == 2 else w.unsqueeze(1)  # (B , 1)
        assert J.dim() == 3, ("J wrong rank", J.shape)
        assert w.dim() == 2,  ("w wrong rank", w.shape)

        if out_dim is None:                             # w : (B,O)
            # keep the output axis (O) intact
            g = torch.einsum('bo,bop->op', w, J)        # (O,P)
            return g                                   # **(O,P)**    sign flip because of residual convention
        else:                                           # single column
            # w : (B,) or (B,1)  →  ensure (B,1)
            if w.ndim == 1: w = w.unsqueeze(1)          # (B,1)
            g = torch.einsum('bo,bop->p', w, J)         # (P,)
            return g.unsqueeze(0)                      # **(1,P)**    sign flip because of residual convention

    def diag(self, c, out_dim=None):
        J = self._jacobian(c, out_dim)
        return (J.reshape(-1, J.size(-1)).square()).sum(0, keepdim=True)


# build conveyor with shared parameter ----------------------------------------
h = dt; N_steps = 1 # try the easiest case first!
single_step = LeapfrogStepAdaptor(pot, h)




steps = []
for i in range(N_steps):
    steps.append(LeapfrogStepAdaptor(pot, h, trainable=(i == 0)))

model = nestynet.adaptors.DynamicsSequentialAdaptor(*steps)

print("Total trainable parameters =", model.num_parameters())

# ═══════════════════════════════ 5 · SYNTHETIC DATA ═══════════════════════════
def true_step(z):
    x, v = z[...,0:1], z[...,1:2]
    a    = -k_true * x
    v_h  = v + 0.5*dt*a
    x_n  = x + dt*v_h
    a_n  = -k_true * x_n
    v_n  = v_h + 0.5*dt*a_n
    return torch.cat((x_n, v_n), -1)

N = 32
z0 = torch.randn(N, 2, dtype=torch.float64)
zT = true_step(z0)
loader = DataLoader(TensorDataset(z0, zT), batch_size=N)

# ══════════════════════════════ 6 · OPTIMISER SETUP ═══════════════════════════
resmods_factory = lambda _: ResidualsModule([model], loader, device)
cfg = LMConfig(verbose=True, iter_info=1, LM_strategy='matfree', max_iter=30)
opt = Predictive_LM_Optimizer(model.parameters(recurse=False),
                              [resmods_factory], cfg=cfg)

# for epoch in range(30):
#     loss_train, _ = opt.step()
#     if opt.state['halt']:
#         break



# ------------------------------------------------------------
# B · pick a mini batch
# ------------------------------------------------------------
B = 4
z = torch.randn(B, 2, device=device)

# ------------------------------------------------------------
# 1 · build ‘state’ and matching probe
# ------------------------------------------------------------
state = {**{k: p for k, p in single_step.named_parameters()},
         **{k: b for k, b in single_step.named_buffers()}}

probe_state = {k: torch.randn_like(t) for k, t in state.items()}

# flat probe in **OSTP** order for the analytic call
probe_TSOP = torch.cat([t.flatten() for t in probe_state.values()])
probe_vec  = tsop_to_ostp(probe_TSOP, pot.base_model)    # (P,)

# ------------------------------------------------------------
# 2 · analytic J·v   (residual Jacobian)
# ------------------------------------------------------------
cache = single_step.build_cache((z, torch.zeros(B, 1, device=z.device)))
jvp_analytic = single_step.jvp(cache, probe_vec)         # (B , 2)

# ------------------------------------------------------------
# 3 · autograd J·v   (forward Jacobian)
# ------------------------------------------------------------
def fwd(state_):
    return torch.func.functional_call(single_step, state_, (z,))

_, jvp_auto = torch.func.jvp(fwd, (state,), (probe_state,))

# ------------------------------------------------------------
# 4 · compare  (-expect sign flip-)
# ------------------------------------------------------------
err = (jvp_analytic + jvp_auto).norm() / jvp_auto.norm()
print(f"relative error = {err:.2e}")          # want ≲ 1e-8

# sanity prints if you like
print(jvp_analytic); print(jvp_auto)



# ─────────────────────────────────────────────────────────────
#   Adjoint test:   <J·v , w>  ==  <v , Jᵀ·w>
# ─────────────────────────────────────────────────────────────
B = 8                     # any batch size
z = torch.randn(B, 2, device=device)
y_dummy = torch.zeros(B, 2, device=device)   # shape matches model output

cache = single_step.build_cache((z, y_dummy))

P = single_step.num_parameters()             # 3 (in this toy setup)
O = 2                                        # residual dimension

# random probes
v = torch.randn(P,  dtype=torch.float64, device=device)
w = torch.randn(B, O, dtype=torch.float64, device=device)

# analytic J·v  and Jᵀ·w
Jv   = single_step.jvp(cache, v)                   # (B , O)
JTw  = single_step.vjp(cache, w).squeeze(0)        # (P ,)

lhs = (Jv * w).sum()                               # scalar
rhs = (v  * JTw).sum()                             # scalar

err = (lhs - rhs).abs() / (lhs.abs() + rhs.abs() + 1e-20)
print(f"adjoint relative error = {err:.2e}")








# ------------------------------------------------------------
# B · pick a mini batch
# ------------------------------------------------------------
B = 4
z = torch.randn(B, 2, device=device)

# ------------------------------------------------------------
# 1 · build ‘state’ and matching probe
# ------------------------------------------------------------
state = {**{k: p for k, p in model.named_parameters()},
         **{k: b for k, b in model.named_buffers()}}

probe_state = {k: torch.randn_like(t) for k, t in state.items()}

# flat probe in **OSTP** order for the analytic call
probe_TSOP = torch.cat([t.flatten() for t in probe_state.values()])
probe_vec  = tsop_to_ostp(probe_TSOP, pot.base_model)    # (P,)

# ------------------------------------------------------------
# 2 · analytic J·v   (residual Jacobian)
# ------------------------------------------------------------
cache = model.build_cache((z, torch.zeros(B, 1, device=z.device)))
jvp_analytic = model.jvp(cache, probe_vec)         # (B , 2)

# ------------------------------------------------------------
# 3 · autograd J·v   (forward Jacobian)
# ------------------------------------------------------------
def fwd(state_):
    return torch.func.functional_call(model, state_, (z,))

_, jvp_auto = torch.func.jvp(fwd, (state,), (probe_state,))

# ------------------------------------------------------------
# 4 · compare  (-expect sign flip-)
# ------------------------------------------------------------
err = (jvp_analytic + jvp_auto).norm() / jvp_auto.norm()
print(f"relative error = {err:.2e}")          # want ≲ 1e-8

# sanity prints if you like
print(jvp_analytic); print(jvp_auto)



probe_vec = tsop_to_ostp(probe_TSOP, pot.base_model)
cache0    = single_step.build_cache((z, torch.zeros(B,1,device=z.device)))
cacheF    = model.build_cache((z, torch.zeros(B,1,device=z.device)))

jvp0 = single_step.jvp(cache0, probe_vec)
jvpF = model.jvp(cacheF, probe_vec)

print("max rel diff:", (jvp0 - jvpF).abs().max() / jvp0.abs().max())
print("jvp0:", jvp0)
print("jvpF:", jvpF)

