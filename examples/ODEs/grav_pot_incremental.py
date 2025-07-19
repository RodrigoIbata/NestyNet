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

import matplotlib.pyplot as plt

from nestynet.default_setup import dtype, np_dtype, initialize_environment
prng_global = initialize_environment(seed=42)


torch.set_default_dtype(torch.float64)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

Epochs_LM = 1000                       # Number of epochs to run LM for

dt_data   = 1e-5          # super-fine for “truth” integrator
dt_model  = 1e-3          # what each leap-frog step will use
N_steps   = 1
time_tot  = dt_model * N_steps
h         = dt_model      # in LeapfrogStepAdaptor
N_data = 1000
model_scale = 1.0

num_segments = 2

# ══════════════════════════════════ 1 · SEGMENTED Φ ═══════════════════════════
net = nestynet.nets.NestyNet_Model(
        "G_Model",
        Nout_size    = 1,
        Nx_size      = 2,
        num_segments = num_segments,
        model_scale  = model_scale,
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
    def _acc(self, cache_or_x):                 # −∇Φ, returns (B,2)
        return -self.pot.grad(cache_or_x).squeeze(1)

    def _jac_param_acc(self, pot_cache):
        """
        Exact per-sample ∂a/∂θ     -  shape (B, 2, P)
        """
        x  = pot_cache['x']                       # (B,2)
        bm = self.pot.base_model                  # underlying G_Model

        segments = self.pot.segments
        if segments is None:                      # default: all segments
            segments = torch.arange(
                bm.num_segments, device=x.device, dtype=torch.long)

        # (B, 1, Nx=2, P)  – gradient of Φ wrt x and θ, in OSTP order
        dgrad = bm.grad_analytic_jacobian(x, segments).squeeze(1)  # (B,2,P)

        return -dgrad    # a = −∇Φ
    
    def _hessian_x(self, cache):
        # exact ∂a/∂x (includes off-diagonal terms)
        return -self.pot.grad_grad(cache).squeeze(1)    # shape (B,2,2)
    
    # ----- forward ----------------------------------------------------
    def forward(self, z):
        x, v = z[...,:2], z[...,2:]
        a0   = self._acc(x)                       # (B,2)
        v_h  = v + 0.5*self.h*a0
        x_n  = x + self.h*v_h
        a1   = self._acc(x_n)
        v_n  = v_h + 0.5*self.h*a1
        return torch.cat((x_n, v_n), -1)

    # ----- cache ------------------------------------------------------
    def build_cache(self, data, **kw):
        z, _ = data
        x, v = z[...,:2], z[...,2:]

        B = x.shape[0]
        y_dummy = torch.zeros(B, 1, dtype=x.dtype, device=x.device)

        # ---------- 1st force eval -----------------------------------
        c0 = self.pot.build_cache((x, y_dummy), **kw)

        # • gradient −∇Φ -------------------------------------------------
        if 'grad' not in c0:                              # not cached yet
            c0['grad'] = self.pot.grad(c0)                # (B,1,2)
        a0 = -c0['grad'].squeeze(1)                       # (B,2)

        # • Hessian ∂a/∂x -----------------------------------------------
        if 'grad_grad' not in c0:
            c0['grad_grad'] = self.pot.grad_grad(c0)      # (B,1,2,2)
        A0 = -c0['grad_grad'].squeeze(1)                  # (B,2,2)

        if self.trainable:                                # param-Jacobian once
            J0 = self._jac_param_acc(c0)                  # (B,2,P)

        v_h = v + 0.5 * self.h * a0
        x_n = x + self.h * v_h

        # ---------- 2nd force eval -----------------------------------
        c1 = self.pot.build_cache((x_n, y_dummy), **kw)

        if 'grad' not in c1:
            c1['grad'] = self.pot.grad(c1)
        a1 = -c1['grad'].squeeze(1)

        if 'grad_grad' not in c1:
            c1['grad_grad'] = self.pot.grad_grad(c1)
        A1 = -c1['grad_grad'].squeeze(1)

        if self.trainable:
            J1 = self._jac_param_acc(c1)                  # (B,2,P)

        # ------------------------------------------------------------
        # 2.  parameter Jacobian ∂z′/∂θ  (B,4,P)
        # -----------------------------------------------------------
        h2   = 0.5 * self.h
        if self.trainable:
            # --- position rows ------------------------------------------------
            Jpos   = (self.h * h2) * J0               # (B,2,P)

            # --- total derivative of a₁ wrt θ  (chain rule) -------------------
            J1_tot = J1 + torch.einsum('bij,bjp->bip', A1, Jpos)  # (B,2,P)

            # --- velocity rows -------------------------------------------------
            Jvel = h2 * (J0 + J1_tot)                 # (B,2,P)

            # --- assemble parameter block  (B,4,P) ----------------------------
            Jpar = torch.cat((Jpos, Jvel), 1)
        else:
            Jpar = z.new_empty(B, 4, 0)        
        # ----------  add to cache so Sequential adaptor finds it  ----------
        cache = dict(
            x=z,
            f=torch.cat((x_n, v_h + 0.5*self.h*a1), -1),
            v_half=v_h,
            pot0=c0, pot1=c1,
            O=4, S=1, Pseg=self.num_parameters(),
            jac=Jpar,          # ∂z′/∂θ
            J0=J0 if self.trainable else None,
            J1=J1 if self.trainable else None,
            H0=A0,  H1=A1     # store Hessians for reuse
        )
        return cache

    # ----- analytic ∂z′/∂z  (unchanged from earlier fix) ---------------
    def _state_jac(self, c):
        h, A0, A1 = self.h, c['H0'], c['H1']
        B = A0.shape[0]
        I = torch.eye(2, dtype=A0.dtype, device=A0.device).expand(B,2,2)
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
        J0 = c['J0'];   J1 = c['J1'];   A1 = c['H1']

        # --- position rows:  ∂x₁/∂θ = (h²/2) * ∂a₀/∂θ --------------------
        # This is correct as-is.
        Jpos = (self.h * h2) * J0                     # (B,2,P)

        # --- velocity rows: ∂v₁/∂θ = (h/2) * (∂a₀/∂θ + d(a₁)/dθ) ----------
        # FIX: Calculate the total derivative of a₁ w.r.t θ using the chain rule.
        # d(a₁)/dθ = (∂a/∂θ)|_{x₁} + (∂a/∂x)|_{x₁} * (∂x₁/∂θ)
        J1_total = J1 + torch.einsum('bij, bjp -> bip', A1, Jpos) # (B,2,P)
        Jvel = h2 * (J0 + J1_total)                   # (B,2,P)

        # --- combine and apply residual sign convention --------------------
        J = torch.cat((Jpos, Jvel), dim=1)           # (B,4,P)

        J = -J  # Sign flip for residual convention (J_r = -J_f)
        
        if out_dim is None:
            return J
        # keep the middle “output” axis so the shape is (B, 1, P)
        return J[:, out_dim:out_dim+1]

    def jvp(self, cache, v, *, out_dim=None):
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
        I = 4                       # state dimension   (x,y,vx,vy)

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

    def vjp(self, cache, w, *, out_dim=None):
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
single_step = LeapfrogStepAdaptor(pot, h)


steps = []
for i in range(N_steps):
    steps.append(LeapfrogStepAdaptor(pot, h, trainable=(i == 0)))

model = nestynet.adaptors.DynamicsSequentialAdaptor(*steps)

print("Total trainable parameters =", model.num_parameters())   # should be 32

# ═══════════════════════════════ 5 · SYNTHETIC DATA ═══════════════════════════
G_true = 1.0
def true_acc(pos):
    r3i = pos.pow(2).sum(-1,keepdim=True).rsqrt()**3
    return -G_true*pos*r3i

def propagate_rk4(z0, dt, sub=2000):
    h = dt/sub; z = z0.clone()
    for _ in range(sub):
        p,v = z[...,:2],z[...,2:]
        k1 = torch.cat((v, true_acc(p)), -1)
        p2,v2 = p+0.5*h*k1[...,:2], v+0.5*h*k1[...,2:]
        k2 = torch.cat((v2,true_acc(p2)), -1)
        p3,v3 = p+0.5*h*k2[...,:2], v+0.5*h*k2[...,2:]
        k3 = torch.cat((v3,true_acc(p3)), -1)
        p4,v4 = p+h*k3[...,:2], v+h*k3[...,2:]
        k4 = torch.cat((v4,true_acc(p4)), -1)
        z += h/6*(k1+2*k2+2*k3+k4)
    return z

COEF = [0.5153528374311229364,
        -0.085782019412973646,
         0.4415830236164665242,
         0.1288461583653841854]

def propagate_suzuki(z, dt, sub):
    h = dt / sub
    for _ in range(sub):
        for c in COEF:
            p, v = z[...,:2], z[...,2:]
            v += 0.5 * c * h * true_acc(p)
            p +=       c * h * v
            v += 0.5 * c * h * true_acc(p)
    return z

def sample_ic(N):
    r = torch.empty(N).uniform_(0.5, 1.5)
    phi = torch.empty(N).uniform_(0, 2*math.pi)
    pos = torch.stack((r*torch.cos(phi), r*torch.sin(phi)), 1)
    vel = torch.stack((-torch.sin(phi), torch.cos(phi)), 1)*torch.sqrt(G_true/r).unsqueeze(1)
    return torch.cat((pos, vel), 1)

z0 = sample_ic(N_data)
zT = propagate_suzuki(z0, dt = time_tot, sub = int(time_tot / dt_data))

loader = DataLoader(TensorDataset(z0, zT), batch_size=N_data, shuffle=True)

# ══════════════════════════════ 6 · OPTIMISER SETUP ═══════════════════════════
resmods_factory = lambda _: ResidualsModule([model], loader, device)
cfg = LMConfig(verbose=False, iter_info=5, LM_strategy='direct_solve')
opt = Predictive_LM_Optimizer(model.parameters(recurse=False),
                              [resmods_factory], cfg=cfg)


@torch.no_grad()
def show_prediction_vs_truth(z0, model,
                             dt_total      = time_tot,
                             n_fine_sub    = int(time_tot / dt_data),
                             N_show        = 100,
                             figsize=(6,6)):
    """
    Pick N_show ICs → one coarse model step vs. fine RK/Suzuki reference.
    Plots: • reference end-points  • model end-points  → error arrows.
    """
    device = z0.device
    # pick a subset for clarity
    idx  = torch.randperm(z0.size(0))[:N_show]
    z_ic = z0[idx].clone()

    # reference with very fine propagator
    z_ref = propagate_suzuki(z_ic.clone(),
                             dt = dt_total,
                             sub = n_fine_sub)

    # model prediction (N_steps leap-frog conveyor)
    z_pred = model(z_ic.clone())

    # ---------- plot ---------------------------------------------------
    plt.figure(figsize=figsize)
    # truth
    plt.scatter(z_ic[:,0].cpu(),  z_ic[:,1].cpu(),
                c='red', label='ICs', s=30)
    # truth
    plt.scatter(z_ref[:,0].cpu(),  z_ref[:,1].cpu(),
                c='C0', label='reference', s=30)
    # prediction
    plt.scatter(z_pred[:,0].cpu(), z_pred[:,1].cpu(),
                facecolors='none', edgecolors='C3',
                label='model', s=30, linewidth=1.2)
    # residual arrows
    for a,b,c in zip(z_ic.cpu(), z_ref.cpu(), z_pred.cpu()):
        plt.arrow(a[0], a[1],
                  (b[0]-a[0])*1, (b[1]-a[1])*1,
                  head_width=0.02, head_length=0.03,
                  length_includes_head=True,
                  color='0.4', alpha=0.6)
        plt.arrow(a[0], a[1],
                  (c[0]-a[0])*1, (c[1]-a[1])*1,
                  head_width=0.02, head_length=0.03,
                  length_includes_head=True,
                  color='0.6', alpha=0.6)

    plt.gca().set_aspect('equal')
    plt.xlabel('x'); plt.ylabel('y')
    plt.title(f'One step  Δt = {dt_total:.2e}   (before training)')
    plt.legend()
    plt.tight_layout()
    plt.show()

# show_prediction_vs_truth(z0, model, N_show=N_data//10)

# # ═══════════════════════════════ 7 · TRAINING LOOP ════════════════════════════
# for epoch in range(Epochs_LM):
#     loss_train, _ = opt.step()
#     if opt.state['halt']:
#         break


# Training Configuration Dictionary
training_config = {
    'checkpoint_path': 'data/model_checkpoint.pth', # File to save/load state
    'load_checkpoint': False,                # Set to True to resume, False to start fresh
    'Epochs_LM': Epochs_LM,                  # TOTAL max epochs for the entire run

    # --- Incremental Training Settings ---
    'incremental_training': True,            # Set to False for standard training
    'num_segments': num_segments,            # total segments
    'segments_to_activate_per_phase': 1,     # Number of NEW segments per main phase
    'epochs_subphase_A': 20,                # Epochs training ONLY new segments
    'epochs_subphase_B': 20,                # Epochs training ALL active segments
}

# Instantiate and run Trainer:
trainer = nestynet.training_utils.IncrementalTrainer(model, opt, training_config, device)
training_losses, validation_losses = trainer.train()



# show_prediction_vs_truth(z0, model, N_show=N_data//10)

