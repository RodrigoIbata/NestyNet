#!/usr/bin/env python
# ---------------------------------------------------------------------
#  Simple gravitational test – analytic time‑conveyor demonstration
#
#  Scenario
#  ========
#  •  A particle moves in the 2‑D central potential    Φ(r)=‑GM / r
#  •  True GM = 1.0 (used only to generate the targets)
#  •  We give the optimiser *only* initial state→final state pairs
#    separated by Δt = 2.0  s.
#  •  The model stack:
#         analytic G_Model  (x,y) → (a_x , a_y)
#         VectorFieldAdaptor         builds (ẋ,ẏ,a_x,a_y)
#         2 000× RK4StepAdaptor (h=1 ms)   ← time conveyor
#  •  LM updates the network weights so that the propagated
#    end‑state matches the ground‑truth after 2 s.
#
#  Result: on a CPU laptop the whole run converges in a few hundred
#  LM iterations; wall‑clock a few seconds, autograd tape ∼40 × slower.
# ---------------------------------------------------------------------
import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))


import torch, math, itertools, random
from torch.utils.data import DataLoader, TensorDataset

import nestynet                                         # ← your package
from nestynet.default_setup import dtype, initialize_environment
from nestynet.adaptors.advanced_adaptors import provider_offset


# --------------- global dtype / device ------------------------------
torch.set_default_dtype(torch.float64)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
prng_global = initialize_environment(seed=123)

# ----------------------------------------------------------------------
#  Symplectic leap-frog (DKD) adaptor – parameter-free
# ----------------------------------------------------------------------
class LeapfrogStepAdaptor_autograd(nestynet.adaptors.LAProvider, torch.nn.Module):
    """
    One DKD leap-frog step
        z = (x , v)  ∈ ℝ^{2d},     f_acc(x,t;θ)  gives acceleration
    
      v_{n+1/2} = v_n + ½h  a(x_n,t)
      x_{n+1}   = x_n +   h  v_{n+1/2}
      v_{n+1}   = v_{n+1/2} + ½h  a(x_{n+1},t+h)
    
    Shares *all* parameters with the underlying acceleration LAProvider,
    therefore   num_parameters() = 0.
    """
    def __init__(self, f_acc: nestynet.adaptors.LAProvider, h: float):
        torch.nn.Module.__init__(self)
        nestynet.adaptors.LAProvider.__init__(self)
        self.f_acc = f_acc
        self.h     = h

        # --- dummy parameter (0 elements, no grad) -----------------
        self.register_parameter(
            "dummy_param", torch.nn.Parameter(torch.empty(0), requires_grad=False)
        )

    # ---------------- make optimiser see the real weights ------------
    def num_parameters(self):           return self.f_acc.num_parameters()

    def parameters(self, *args, **kw):  return self.f_acc.parameters(*args, **kw)

    def named_parameters(self,*a,**k):  return self.f_acc.named_parameters(*a,**k)

    # ---- one shared parameter block for every step -------------------
    def blocks(self, *args, **kw):
        P = self.f_acc.num_parameters()                    # 32

        # the wrapper will add this offset again
        off = provider_offset.get(id(self), 0)

        g_map = torch.arange(P, device=self.h.device, dtype=torch.long) - off

        yield dict(
            segments=None,
            global_map   = g_map,
            analytic_map = g_map,          # same shift for JTJ
            dimension_map=None,
            weight=1.0,
        )

    # ---------- forward -----------------------------------------------
    @torch.no_grad()
    def forward(self, z):
        """z (...,2d) with pos=z[...,:d]  vel=z[...,d:]"""
        d  = z.shape[-1]//2
        x, v = z[...,:d], z[...,d:]
        a0   = self.f_acc(x)                   # acceleration at x_n
        v_half = v + 0.5*self.h * a0
        x_new  = x +       self.h * v_half
        a1     = self.f_acc(x_new)    # acc at x_{n+1}
        v_new  = v_half + 0.5*self.h * a1
        return torch.cat((x_new, v_new), -1)

    # ---------- caches & analytic hooks --------------------------------
    def build_cache(self, data, **kw):
        z, _ = data
        d  = z.shape[-1]//2
        x, v = z[...,:d], z[...,d:]
        a0_cache = self.f_acc.build_cache((x, torch.zeros_like(x)), **kw)
        a0 = a0_cache['f'][..., -d:]
        v_half = v + 0.5*self.h * a0
        x_new  = x +       self.h * v_half
        a1_cache = self.f_acc.build_cache((x_new, torch.zeros_like(x_new)), **kw)
        a1 = a1_cache['f'][..., -d:]
        z_new = torch.cat((x_new, v_half + 0.5*self.h * a1), -1)
        return dict(x=z, z_new=z_new,        # for residuals
                    a0_cache=a0_cache, 
                    a1_cache=a1_cache,
                    v_half=v_half,
                    f=z_new, O=z_new.shape[-1],
                    SegmentedModel=False, S=1, Pseg=0)

    # --- ∂z_{n+1}/∂z_n  (needed by SequentialAdaptor) ------------------
    def grad(self, cache, *, out_dim=None):
        """
        Analytic ∂z_{n+1}/∂z_n for one DKD leap-frog step.
        Must return   (batch , O , I)   when out_dim is None.
        """
        z = cache['x'].detach().requires_grad_(True)      # (B , I)
        z1 = self.forward(z)                              # (B , O)

        if out_dim is None:
            J = torch.autograd.functional.jacobian(
                    lambda zz: self.forward(zz), z,
                    create_graph=True)                    # (B , O , B , I)

            # ---- collapse the duplicate batch axis --------------------
            if J.dim() == 4:                              # (B , O , B , I)
                B, O, _, I = J.shape
                # J[b, :, b, :]  for every batch index b
                J = torch.stack([J[b, :, b, :] for b in range(B)], dim=0)
                # now            -> (B , O , I)

            return J

        # ------- single-column path ------------------------------------
        g = torch.autograd.grad(
                z1[:, out_dim].sum(), z,
                retain_graph=True, create_graph=True)[0]   # (B , I)
        return g

    # ------------------------------------------------------------------
    # analytic JVP  (∂f/∂θ) · v      ← *** optimiser needs this ***
    # ------------------------------------------------------------------
    def analytic_jvp_from_cache(self, cache, v, out_dim=None):
        h = self.h
        d = cache['v_half'].shape[-1]        # 2 for planar problem

        da0 = self.f_acc.analytic_jvp_from_cache(
                cache['a0_cache'], v, out_dim=None)
        da1 = self.f_acc.analytic_jvp_from_cache(
                cache['a1_cache'], v, out_dim=None)

        dx = 0.5 * h * h * da0
        dv = 0.5 * h * (da0 + da1)
        Jv = torch.cat((dx, dv), dim=-1)

        if out_dim is not None:
            Jv = Jv[:, out_dim]

        return Jv

    def analytic_vjp_from_cache(self, cache, w, out_dim=None):
        """
        w : (B , 2d)   cotangent wrt z' = (x' , v')
        returns (1 , P) with P = 32
        """
        h   = self.h
        B   = w.shape[0]
        d   = w.shape[-1] // 2
        w_x , w_v = w[..., :d] , w[..., d:]        # split

        # coefficients that hit  a0(x)  and  a1(x')
        #   x' = x + h v + ½ h² a0
        #   v' = v + ½ h a0 + ½ h a1
        coeff_a0 = 0.5*h*h * w_x  + 0.5*h * w_v    # (B , d)
        coeff_a1 =                 0.5*h * w_v     # (B , d)

        # propagate to the acceleration network
        g0 = self.f_acc.analytic_vjp_from_cache(
                 cache['a0_cache'], coeff_a0, out_dim=None)   # (1 , 32)
        g1 = self.f_acc.analytic_vjp_from_cache(
                 cache['a1_cache'], coeff_a1, out_dim=None)   # (1 , 32)

        return g0 + g1                                         # (1 , 32)

    # tell the optimiser which names to use
    jvp = analytic_jvp_from_cache
    vjp = analytic_vjp_from_cache

# ----------------------------------------------------------------------
#  Symplectic leap-frog (DKD) adaptor – **analytic gradients**
# ----------------------------------------------------------------------
class LeapfrogStepAdaptor(nestynet.adaptors.LAProvider,
                          torch.nn.Module):
    """
    One DKD leap-frog step

        z = (x , v) ∈ ℝ^{2d},   a = f_acc(x)

        v½  = v + ½ h a(x)
        x'  = x +   h v½
        v'  = v½ + ½ h a(x')

    The Jacobian w.r.t. the *input state* is

    ..  math::

        \frac{∂x'}{∂x} &= I + \tfrac{h²}{2}A₀,        &
        \frac{∂x'}{∂v} &= h I, \\[6pt]
        \frac{∂v'}{∂x} &= \tfrac{h}{2}\!
                         \bigl(A₀ + A₁(I+ \tfrac{h²}{2}A₀)\bigr), &
        \frac{∂v'}{∂v} &= I + \tfrac{h²}{2}A₁ ,
    """

    def __init__(self, f_acc: nestynet.adaptors.LAProvider, h: float):
        torch.nn.Module.__init__(self)
        nestynet.adaptors.LAProvider.__init__(self)
        self.f_acc, self.h = f_acc, h

    # ------------------------------------------------------------------
    # forward pass (unchanged, but NO torch.no_grad – we need grads now)
    # ------------------------------------------------------------------
    def forward(self, z):
        d          = z.shape[-1] // 2
        x, v       = z[..., :d], z[..., d:]
        a0         = self.f_acc(x)                 # a(x_n)
        v_half     = v + 0.5 * self.h * a0
        x_new      = x +        self.h * v_half
        a1         = self.f_acc(x_new)             # a(x_{n+1})
        v_new      = v_half + 0.5 * self.h * a1
        return torch.cat((x_new, v_new), -1)       # z_{n+1}

    # ------------------------------------------------------------------
    # cache – we store everything once to reuse in grad / jvp / vjp
    # ------------------------------------------------------------------
    def build_cache(self, data, **kw):
        z, _ = data                      # z only, y ignored
        d    = z.shape[-1] // 2
        x, v = z[..., :d], z[..., d:]

        acc_provider = self.f_acc.accel        # <-- underlying  (x,y) → (ax,ay)

        # --- a(x_n) and ∂a/∂x -------------------------------------------
        a0_cache = acc_provider.build_cache((x, torch.zeros_like(x)), **kw)
        A0       = acc_provider.grad(a0_cache)
        if A0 is None:                       # fallback
            print("Warning: no analytic Jacobian for acceleration")
            A0 = torch.autograd.functional.jacobian(
                    lambda xx: acc_provider(xx), x,
                    create_graph=True)
        a0 = a0_cache['f']                   # (B , 2)

        # half–kick & drift
        v_half = v + 0.5 * self.h * a0
        x_new  = x +        self.h * v_half

        # --- a(x_{n+1}) and Jacobian ------------------------------------
        a1_cache = acc_provider.build_cache((x_new, torch.zeros_like(x_new)), **kw)
        A1       = acc_provider.grad(a1_cache)
        if A1 is None:
            print("Warning: no analytic Jacobian for acceleration")
            A1 = torch.autograd.functional.jacobian(
                    lambda xx: acc_provider(xx), x_new,
                    create_graph=True)
        a1 = a1_cache['f']                   # (B , 2)

        z_new = torch.cat((x_new,
                           v_half + 0.5*self.h*a1), -1)

        return dict(x=z,              # (B , 2d)
                    f=z_new,          # forward output
                    A0=A0, A1=A1,     # two d×d Jacobians
                    v_half=v_half,
                    O=2*d, S=1, Pseg=0)

    # ------------------------------------------------------------------
    # analytic Jacobian wrt **state**
    # ------------------------------------------------------------------
    def _assemble_J(self, cache):
        """
        Build analytic Jacobian  ∂z'/∂z  for one DKD step.
        Returns a tensor of shape (B , 2d , 2d).
        """
        B, d = cache['A0'].shape[0], cache['A0'].shape[-1]
        h    = self.h

        # make a batched identity      (B , d , d)
        I = torch.eye(d, dtype=cache['A0'].dtype,
                        device=cache['A0'].device).expand(B, d, d)

        A0, A1 = cache['A0'], cache['A1']            # (B , d , d)

        dx_dx = I + 0.5 * h * h * A0                 # (B , d , d)
        dx_dv = h * I                                # (B , d , d)

        # bmm for batch mat-mul
        dv_dx = 0.5 * h * (A0 + torch.bmm(A1, dx_dx))   # (B , d , d)
        dv_dv = I + 0.5 * h * h * A1                    # (B , d , d)

        # assemble block matrix
        top = torch.cat((dx_dx, dx_dv), dim=-1)      # (B , d , 2d)
        bot = torch.cat((dv_dx, dv_dv), dim=-1)      # (B , d , 2d)
        J   = torch.cat((top,   bot),   dim=-2)      # (B , 2d , 2d)

        return J

    def grad(self, cache, *, out_dim=None):
        J = self._assemble_J(cache)          # (B , 2d , 2d)
        return J if out_dim is None else J[:, out_dim]

    # ------------ ∂f/∂θ — we have **no** own parameters ---------------
    def analytic_jvp_from_cache(self, cache, v, out_dim=None):
        # v has shape (0,) because P_self = 0
        return v.new_zeros(1, 0)             # shape (1 , 0)

    def analytic_vjp_from_cache(self, cache, w, out_dim=None):
        return w.new_zeros(1, 0)             # shape (1 , 0)

    # --- no *own* parameters -----------------------------------------
    num_parameters         = lambda self: 0
    parameters             = lambda *a, **k: ()
    blocks                 = lambda *a, **k: iter(())
    jvp = analytic_jvp_from_cache
    vjp = analytic_vjp_from_cache

# ---------------------------------------------------------------------
# 1.  Analytic acceleration network  (x,y) → (a_x , a_y)
# ---------------------------------------------------------------------
def build_accel_network(Nx=2, Nout=2, *, num_segments=2,
                        model_name="G_Model",
                        model_scale=0.1, dtype=dtype, device=device):

    net = nestynet.nets.NestyNet_Model(
            model_name, Nout, Nx, num_segments,
            model_scale, dtype, device).to(device)

    adaptor = nestynet.adaptors.SegmentedAdaptor(
                net, segments=torch.arange(num_segments, device=device))
    return adaptor                                    # LAProvider

accel_adaptor = build_accel_network()

# ---------------------------------------------------------------------
# 2.  Vector‑field adaptor  z=(x,y,vx,vy) → ẋ
# ---------------------------------------------------------------------
class GravityVectorFieldAdaptor(nestynet.adaptors.LAProvider,
                                torch.nn.Module):
    """
    Wraps an acceleration LAProvider so that the output is
        (vx, vy, ax, ay)  with shared parameters.
    """
    def __init__(self, accel: nestynet.adaptors.LAProvider):
        torch.nn.Module.__init__(self)          # 1) make PyTorch happy
        nestynet.adaptors.LAProvider.__init__(self)   # 2) optional; no-op in most builds
        self.accel = accel                      # now safe – a real sub-module

    # ---- boiler-plate delegation ------------------------------------
    def num_parameters(self):           return self.accel.num_parameters()
    def parameters(self,*a,**k):        return self.accel.parameters(*a,**k)
    def named_parameters(self,*a,**k):  return self.accel.named_parameters(*a,**k)
    def blocks(self,*a,**k):            yield from self.accel.blocks(*a,**k)

    # ---- forward ----------------------------------------------------
    def forward(self, z, t=None):
        pos, vel = z[..., :2], z[..., 2:]
        acc      = self.accel(pos)                 # (…,2)
        return torch.cat((vel, acc), dim=-1)       # (…,4)

    # ---- caches & analytic hooks  -----------------------------------
    def build_cache(self, data, **kw):
        # --------------------------------------------------
        # Case A  data = ((z , t) , y)      ← normal path
        # Case B  data = (pos , dummy)      ← leap-frog inner call
        # --------------------------------------------------
        first, second = data

        # --- internal call from Leap-frog ---------------------------------
        if isinstance(first, torch.Tensor) and first.shape[-1] == 2:      # Case B
            pos = first
            z   = torch.cat((pos, torch.zeros_like(pos)), -1)
            t   = None
            y   = second

        # --- special guard: we forwarded (pos , None) ourselves ----------
        elif isinstance(first, tuple) and len(first) == 2 and first[1] is None:
            pos = first[0]
            z   = torch.cat((pos, torch.zeros_like(pos)), -1)
            t   = None
            y   = second

        # --- normal top-level path ---------------------------------------
        else:                                                             # Case A
            (z, t) = first
            y      = second
            pos    = z[..., :2]

        acc_cache = self.accel.build_cache((pos, torch.zeros_like(pos)), **kw)

        cache = dict(
            z      = z,
            f      = torch.cat((z[..., 2:], acc_cache['f']), -1),
            O      = 4,
            inner  = acc_cache,          # keep for vjp/jvp if you need them
            accel_cache = acc_cache      # <- we’ll use it in .grad()
        )
        return cache

    # ------------------------------------------------------------------
    # analytic Jacobian w.r.t. the STATE  z = (x,y,vx,vy)
    # ------------------------------------------------------------------
    def grad(self, cache, *, out_dim=None):
        """
        Full Jacobian  d f(z) / d z,
        or a single column when `out_dim` is given.
        """
        z = cache['z']
        B = z.shape[0]                   # batch
        d = 2                            # spatial dimension

        # ask the underlying provider for its analytic Jacobian wrt (x,y)
        A = self.accel.grad(cache['accel_cache'],
                            out_dim=None if out_dim is None
                                            else max(0, out_dim-2))
        # A shape:  (B, 2, 2)   if out_dim is None
        #           (B, 2)      if single column requested

        if out_dim is None:
            # -------- full 4×4 matrix for every batch element -----------
            J = torch.zeros(B, 2*d, 2*d, dtype=z.dtype, device=z.device)

            # dv / dv  = I
            J[:, 0, 2] = 1.0
            J[:, 1, 3] = 1.0

            # da / dx  = A
            J[:, 2:, :2] = A             # broadcast works for both shapes
            return J                     # (B , 4 , 4)

        # -------- single-column path -----------------------------------
        g = torch.zeros(B, 2*d, dtype=z.dtype, device=z.device)

        if out_dim < 2:                  # requesting vx or vy column
            g[:, out_dim + 2] = 1.0      # dv_i / d v_j  = δ_ij
        else:                            # requesting ax or ay column
            g[:, :2] = A                 # da_i / d x_j
        return g                         # (B , 4)

    # ---------- parameter JVP / VJP w.r.t. θ -------------------------
    def analytic_jvp_from_cache(self, cache, v, out_dim=None):
        inner = cache["accel_cache"]          # <<< use the inner cache
        jvp_acc = self.accel.analytic_jvp_from_cache(
            inner, v,
            out_dim=None if out_dim is None else max(out_dim-2, 0)
        )
        if out_dim is None:                       # (B,2) → (B,4)
            zeros = torch.zeros_like(jvp_acc)
            return torch.cat((zeros, jvp_acc), -1)
        if out_dim < 2:                           # vx / vy
            return jvp_acc.new_zeros(jvp_acc.shape[0])
        return jvp_acc[:, out_dim-2]              # ax / ay column

    def analytic_vjp_from_cache(self, cache, w, out_dim=None):
        inner = cache["accel_cache"]              # cache of the (x,y) → (ax,ay) net
        B     = w.shape[0]

        if out_dim is None:
            # full 4-vector; keep only acceleration part
            w_acc = w[..., 2:]                    #  (B , 2)
            return self.accel.analytic_vjp_from_cache(inner, w_acc, out_dim=None)

        # ---- single-column call -----------------------------------------
        if out_dim < 2:
            # column 0/1 corresponds to vx, vy  →  zero contribution
            return w.new_zeros(1, self.accel.num_parameters())

        # column 2 or 3  →  ax or ay
        w_acc = torch.zeros(B, 2, dtype=w.dtype, device=w.device)  # (B , 2)
        w_acc[:, out_dim-2] = w                                    # fill the right slot
        return self.accel.analytic_vjp_from_cache(inner, w_acc, out_dim=None)    

vector_field = GravityVectorFieldAdaptor(accel_adaptor)

# ---------------------------------------------------------------------
# 3.  RK4 time conveyor  (2000 steps × 1 ms = 2 s)
# ---------------------------------------------------------------------
h = 1e-3
N = 2000
lf_step   = LeapfrogStepAdaptor_autograd(vector_field, h)
ode_block = nestynet.adaptors.SequentialAdaptor(*[lf_step]*N)

# ------------------------------------------------------------------
# Make the whole conveyor expose *exactly* the 32 shared parameters
# ------------------------------------------------------------------
def _num_parameters(self):                 # 32, not 32·N
    return accel_adaptor.num_parameters()

def _parameters(self, *a, **k):            # forward the iterator
    return accel_adaptor.parameters(*a, **k)

def _named_parameters(self, *a, **k):      # idem
    return accel_adaptor.named_parameters(*a, **k)

def _blocks(self, *a, **k):                # one single block, indices 0…31
    P = accel_adaptor.num_parameters()
    g_map = torch.arange(P, device=device, dtype=torch.long)
    yield dict(
        segments=None,
        global_map   = g_map,          # no per-step offset
        analytic_map = g_map,
        dimension_map=None,
        weight=1.0,
    )

# attach the delegates
ode_block.num_parameters     = _num_parameters.__get__(ode_block)
ode_block.parameters         = _parameters.__get__(ode_block)
ode_block.named_parameters   = _named_parameters.__get__(ode_block)
ode_block.blocks             = _blocks.__get__(ode_block)

with torch.no_grad():
    # flatten accel_adaptor's weights once
    ref_vec = torch.cat([p.detach().flatten()           # 32 numbers
                         for p in accel_adaptor.parameters()])

# replace the empty placeholder by the reference copy
if 'stage_0_managed_params' in ode_block._parameters:
    del ode_block._parameters['stage_0_managed_params']

ode_block.register_parameter(
    'stage_0_managed_params',
    torch.nn.Parameter(ref_vec, requires_grad=True)
)

model = ode_block                     # no outer wrapper
print("Total parameters:", accel_adaptor.num_parameters())

# ---------------------------------------------------------------------
# 5.  Synthetic training / validation data  ---------------------------
# ---------------------------------------------------------------------
G_true = 1.0
def true_acc(pos):
    r2 = (pos**2).sum(-1, keepdim=True)
    inv_r3 = r2.rsqrt()**3
    return -G_true * pos * inv_r3

def propagate_true(z0, dt, n_steps=4000):        # very fine RK4
    h = dt / n_steps
    z = z0.clone()
    for _ in range(n_steps):
        p,v = z[...,:2], z[...,2:]
        k1 = torch.cat((v, true_acc(p)), -1)
        p2 = p + 0.5*h*k1[...,:2]; v2 = v + 0.5*h*k1[...,2:]
        k2 = torch.cat((v2, true_acc(p2)), -1)
        p3 = p + 0.5*h*k2[...,:2]; v3 = v + 0.5*h*k2[...,2:]
        k3 = torch.cat((v3, true_acc(p3)), -1)
        p4 = p + h*k3[...,:2]   ; v4 = v + h*k3[...,2:]
        k4 = torch.cat((v4, true_acc(p4)), -1)
        z  = z + (h/6.0)*(k1 + 2*k2 + 2*k3 + k4)
    return z

Ntrain = Nval =  2_000
def sample_ic(N):
    # random bound orbits
    r0  = torch.empty(N, dtype=dtype).uniform_(0.3, 1.5)
    phi = torch.empty(N, dtype=dtype).uniform_(0, 2*math.pi)
    pos = torch.stack((r0*torch.cos(phi), r0*torch.sin(phi)),1)
    speed = torch.sqrt(G_true/r0)          # circular
    vel  = torch.stack((-speed*torch.sin(phi), speed*torch.cos(phi)),1)
    return torch.cat((pos, vel),1)

z0_train = sample_ic(Ntrain)
zT_train = propagate_true(z0_train, dt=2.0)
z0_val   = sample_ic(Nval)
zT_val   = propagate_true(z0_val, dt=2.0)

dl_train = DataLoader(TensorDataset(z0_train, zT_train),
                      batch_size=Ntrain, shuffle=True, drop_last=True)
dl_val   = DataLoader(TensorDataset(z0_val,  zT_val),
                      batch_size=Nval,   shuffle=False, drop_last=False)

# ---------------------------------------------------------------------
# 6.  Residual‑module factories (same pattern as your previous script)
# ---------------------------------------------------------------------
def factory(loader):
    def fac(_):
        return nestynet.optimizer.ResidualsModule([model], loader, device)
    return fac

res_train = [factory(dl_train)]
res_val   = [factory(dl_val)]

# ---------------------------------------------------------------------
# 7.  LM optimiser ----------------------------------------------------
# ---------------------------------------------------------------------
cfg   = nestynet.optimizer.LMConfig(verbose=False, iter_info=1)
opt   = nestynet.optimizer.Predictive_LM_Optimizer(
            accel_adaptor.parameters(),
            res_train, cfg=cfg,
            residual_module_factories_val=res_val)

# ---------------------------------------------------------------------
# 8.  Training loop ---------------------------------------------------
# ---------------------------------------------------------------------
for epoch in range(500):
    loss_train, loss_val = opt.step()
    if epoch % 25 == 0:
        print(f"epoch {epoch:4d}   train {loss_train:12.3e}   val {loss_val:12.3e}")
    if opt.state['halt']:                 # Levenberg‑Marquardt convergence
        break