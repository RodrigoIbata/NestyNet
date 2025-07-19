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
#  Symplectic leap-frog (DKD) adaptor – **analytic gradients**
# ----------------------------------------------------------------------
class LeapfrogStepAdaptor(nestynet.adaptors.LAProvider,
                          torch.nn.Module):
    """
    One DKD leap-frog step

        z = (x , v) ∈ R^{2d},   a = f_acc(x)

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

    num_parameters      = lambda self: self.f_acc.num_parameters()
    parameters          = lambda self,*a,**k: self.f_acc.parameters(*a,**k)
    named_parameters    = lambda self,*a,**k: self.f_acc.named_parameters(*a,**k)
    blocks              = lambda self,*a,**k: self.f_acc.blocks(*a,**k)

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

        # ── remove the outer “segments” key so the acceleration network
        #    returns its full 32‑weight Jacobian
        kw_inner = {k: v for k, v in kw.items() if k != 'segments'}

        # helper – a tensor listing *all* segments of the acceleration network
        all_segments = self.f_acc.accel.segments           # → tensor([0, 1])

        acc_provider = self.f_acc.accel        # <-- underlying  (x,y) → (ax,ay)

        # --- a(x_n) and ∂a/∂x -------------------------------------------
        a0_cache = acc_provider.build_cache(
                    (x, torch.zeros_like(x)),
                    **{**kw, 'segments': all_segments})     # 32‑column Jacobian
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
        a1_cache = acc_provider.build_cache(
                    (x_new, torch.zeros_like(x_new)),
                    **{**kw, 'segments': all_segments})
        A1       = acc_provider.grad(a1_cache)        
        if A1 is None:
            print("Warning: no analytic Jacobian for acceleration")
            A1 = torch.autograd.functional.jacobian(
                    lambda xx: acc_provider(xx), x_new,
                    create_graph=True)
        a1 = a1_cache['f']                   # (B , 2)

        z_new = torch.cat((x_new,
                           v_half + 0.5*self.h*a1), -1)

        step_P = self.f_acc.accel.num_parameters()   # = 32

        cache = dict(
            x      = z,
            f      = z_new,
            A0     = A0, A1 = A1,
            accel_cache_0 = a0_cache,
            accel_cache_1 = a1_cache,
            v_half = v_half,
            O      = 2*d,            # 4 outputs
            S      = 1,              # ← exactly **one** outer segment
            Pseg   = step_P,         # ← 32 parameters in that segment
        )

        # keep the parameter‑Jacobian so the optimiser never calls grad(cache)
        cache['jac'] = self.analytic_jacobian_from_cache(cache)   # (B,4,32)

        return cache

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


    # ------------------------------------------------------------------
    #  LeapfrogStepAdaptor  – analytic JVP / VJP w.r.t. θ
    # ------------------------------------------------------------------
    def analytic_vjp_from_cache(self, cache, w, *, out_dim=None):
        h2    = 0.5 * self.h
        accel = self.f_acc.accel

        # ---------- full 4‑vector --------------------------------------
        if out_dim is None:
            w_acc = w[:, 2:]                                     # (B,2)
            g0 = h2 * accel.analytic_vjp_from_cache(
                    cache['accel_cache_0'], w_acc, out_dim=None)  # (2,16)
            g1 = h2 * accel.analytic_vjp_from_cache(
                    cache['accel_cache_1'], w_acc, out_dim=None)  # (2,16)
            g  = g0 + g1
            g  = g.reshape(1, -1)                     # <# NEW #>  (1,32)
            return g

        # ---------- single column --------------------------------------
        if out_dim < 2:                                            # vx / vy
            return w.new_zeros(1, accel.num_parameters())          # (1,32)

        local = out_dim - 2
        w2    = w.new_zeros(w.shape[0], 2)                         # (B,2)
        w2[:, local] = w                                           # put adjoint in slot

        g0 = h2 * accel.analytic_vjp_from_cache(
                cache['accel_cache_0'], w2, out_dim=None)         # (2,16)
        g1 = h2 * accel.analytic_vjp_from_cache(
                cache['accel_cache_1'], w2, out_dim=None)         # (2,16)
        g  = g0 + g1
        g  = g.reshape(1, -1)                         # <# NEW #>  (1,32)
        return g
 
    def analytic_jvp_from_cache(self, cache, v, *, out_dim=None):
        """
        J·v counterpart – same padding logic as the VJP.
        """
        h2     = 0.5 * self.h
        accel  = self.f_acc.accel

        # ---------- full 4‑vector --------------------------------------
        if out_dim is None:                              # need (B,4)
            jv0 = h2 * accel.analytic_jvp_from_cache(
                    cache['accel_cache_0'], v, out_dim=None)
            jv1 = h2 * accel.analytic_jvp_from_cache(
                    cache['accel_cache_1'], v, out_dim=None)
            zeros = torch.zeros_like(jv0)                # (B,2)
            return torch.cat((zeros, jv0 + jv1), dim=-1) # (B,4)

        # ---------- single column --------------------------------------
        if out_dim < 2:                                  # vx, vy column
            B = cache['x'].shape[0]
            return v.new_zeros(B)                        # length‑B  zeros

        local = out_dim - 2
        jv0 = h2 * accel.analytic_jvp_from_cache(
                cache['accel_cache_0'], v, out_dim=local)
        jv1 = h2 * accel.analytic_jvp_from_cache(
                cache['accel_cache_1'], v, out_dim=local)
        return jv0 + jv1                                 # (B,)

    # ------------------------------------------------------------------
    # 1.  analytic parameter‑Jacobian  ∂z'/∂θ
    # ------------------------------------------------------------------
    def analytic_jacobian_from_cache(self, cache, *, out_dim_to_process=None):
        h2    = 0.5 * self.h
        accel = self.f_acc.accel

        J0 = accel._get_jacobian_in_cache(cache['accel_cache_0'])  # (B,2,32)
        J1 = accel._get_jacobian_in_cache(cache['accel_cache_1'])  # (B,2,32)

        # print(f"[Leapfrog] J0.shape={J0.shape}  J1.shape={J1.shape}")
        J_acc = h2 * (J0 + J1)                                           # (B,2,32)

        B, _, P = J_acc.shape
        zeros   = J_acc.new_zeros(B, 2, P)                               # for vx,vy
        J_full  = torch.cat((zeros, J_acc), dim=1)                       # (B,4,32)

        return (J_full if out_dim_to_process is None
                else J_full[:, out_dim_to_process])                      # (B,4,32) | (B,32)

    # ------------------------------------------------------------------
    # 2.  state Jacobian  ∂z'/∂z
    # ------------------------------------------------------------------
    def grad(self, cache_or_x, *, out_dim=None):
        # ----------- called with a CACHE dict --------------------------
        if isinstance(cache_or_x, dict):
            J = self._assemble_J(cache_or_x)                 # (B,4,4)
            return J if out_dim is None else J[:, out_dim]   # tensor, never dict

        # ----------- called with a plain tensor ------------------------
        x = cache_or_x
        d = x.shape[-1] // 2
        B = x.shape[0]
        h = self.h

        # rebuild A(x) on the fly
        pos = x[..., :d]
        A   = self.f_acc.grad(pos)                          # (B,2,2)

        I = torch.eye(d, dtype=x.dtype, device=x.device).expand(B, d, d)
        dx_dx = I + 0.5 * h * h * A
        dx_dv = h * I
        dv_dx = 0.5 * h * (A + torch.bmm(A, dx_dx))
        dv_dv = I + 0.5 * h * h * A

        top = torch.cat((dx_dx, dx_dv), -1)
        bot = torch.cat((dv_dx, dv_dv), -1)
        J   = torch.cat((top, bot), -2)                      # (B,4,4)

        return J if out_dim is None else J[:, out_dim]

    # keep the aliases expected by the optimiser
    jvp = analytic_jvp_from_cache
    vjp = analytic_vjp_from_cache
    analytic_jacobian_from_cache = analytic_jacobian_from_cache


class DynamicsSequentialAdaptor(nestynet.adaptors.SequentialSegmentedAdaptor):
    def __init__(self, *stages):
        super().__init__(*stages)

        P_uni   = stages[0].num_parameters()
        print("P_uni:", P_uni)
        nstage  = len(stages)

        self._sizes   = [P_uni] + [0]*(nstage-1)
        self._offsets = list(itertools.accumulate([0] + self._sizes))[:-1]
        print("self._offsets:", self._offsets)
        self._P       = P_uni
        print("self._P:", self._P)

        # keep only the first Parameter tensor
        self._managed_params_names = ["stage_0_managed_params"]
        for i in range(1, nstage):
            if hasattr(self, f"stage_{i}_managed_params"):
                delattr(self, f"stage_{i}_managed_params")

    def _analytic_jacobian_from_cache(self, cache, *, out_dim=None):
        """
        Like the parent method, but ignore stages whose managed-parameter count is zero.
        """
        J_total = None

        for idx, (st, c, sz) in enumerate(
                zip(self._stages, cache['stage_caches'], self._sizes)):

            # 1. Jacobian wrt *this* stage's parameters
            if sz:                                        # only if sz > 0
                Jθ = st._get_jacobian_in_cache(c)         # (B,O_k,sz)
            else:
                Jθ = None                                 # no columns here

            if idx == 0:            # only the first stage owns parameters
                print(f"[DynSeq]  first‑stage Jθ.shape={Jθ.shape}  "
                    f"stage.num_parameters()={st.num_parameters()}")
    
            # 2. Jacobian wrt inputs of this stage
            if J_total is None:
                # first stage: either empty (sz==0) or initial block
                J_total = Jθ
                continue

            J_in = self._get_J_in(st, c)                  # (B,O_k,O_prev)
            J_prev = torch.einsum('bio,bop->bip', J_in, J_total)

            if Jθ is None:                                # sz==0
                J_total = J_prev
            else:
                J_total = torch.cat((J_prev, Jθ), dim=-1)  # append columns

        return J_total[:, out_dim] if out_dim is not None else J_total

    def _analytic_jacobian_from_cache(self, cache, *, out_dim=None):
        """Full J = ∂f/∂θ for the whole conveyor, ignoring stages that own
        zero managed parameters."""
        Jtot = None                                    # running Jacobian
        for idx, (st, ck, psz) in enumerate(
                zip(self._stages, cache['stage_caches'], self._sizes)):

            # --- parameter part for this stage ----------------------
            Jθ = None
            if psz:                                    # this stage *has* parameters
                if isinstance(st, nestynet.adaptors.SegmentedAdaptor):
                    Jθ = st._get_jacobian_in_cache(ck)        # (B,O_k,psz)
                else:
                    Jθ = st.analytic_jacobian_from_cache(ck)  # (B,O_k,psz)

            # --- input‑Jacobian ------------------------------------
            if Jtot is None:                           # first stage
                Jtot = Jθ                              # may be None
            else:
                Jin  = st.grad(ck)                     # (B,O_k,O_prev)
                Jtot = torch.einsum('bio,bop->bip', Jin, Jtot)  # chain rule
                if Jθ is not None:
                    Jtot = torch.cat((Jtot, Jθ), dim=-1)

        return Jtot[:, out_dim] if out_dim is not None else Jtot

    # expose the diagonal of JᵀJ  (needed by LM)
    def analytic_Hessian_diag_from_cache(self, cache, out_dim_to_process=None):
        J = self._analytic_jacobian_from_cache(cache, out_dim=out_dim_to_process)
        print(f"[DynSeq] out_dim={out_dim_to_process}"
            f"  J.shape={J.shape}   P_seen={J.shape[-1]}   self._P={self._P}")
        J = J.reshape(-1, J.size(-1))                 # (B·O , P)
        return (J.square()).sum(0, keepdim=True)      # (1 , P)

    # ---------- tell the optimiser how parameters map -----------------
    def blocks(self, *_, **__):
        off  = provider_offset[id(self)]            # global offset
        base = torch.arange(self._P, device=device) # 0 … 31
        yield dict(
            segments       = None,                  # whole adaptor at once
            global_map     = off + base,            # length 32
            analytic_map   = off + base,            # length 32
            dimension_map  = None,                  # <‑‑ *** IMPORTANT ***
            weight         = 1.0,
        )

# ---------------------------------------------------------------------
# 1.  Analytic acceleration network  (x,y) → (a_x , a_y)
# ---------------------------------------------------------------------
def build_accel_network(Nx=2, Nout=2, *, num_segments=3,
                        model_name="G_Model",
                        model_scale=0.1, dtype=dtype, device=device):

    net = nestynet.nets.NestyNet_Model(
            model_name, Nout, Nx, num_segments,
            model_scale, dtype, device).to(device)

    # ---------------------------------------------------------------
    # tell G_Model to expose every analytic column as its own dimension
    # ---------------------------------------------------------------
    def gmodel_blocks(self, *_, **__):
        off  = provider_offset[id(self)]
        base = torch.arange(self.num_parameters(), device=self.out_lin.device)
        yield dict(
            segments       = None,
            global_map     = off + base,
            analytic_map   = off + base,
            dimension_map  = None,      # << disable (a,b) pairing here >>
            weight         = 1.0,
        )

    net.blocks = gmodel_blocks.__get__(net)          # `net` is the NestyNet_Model

    adaptor = nestynet.adaptors.SegmentedAdaptor(
                net, segments=torch.arange(num_segments, device=device))
    return adaptor                                    # LAProvider



accel_adaptor = build_accel_network()

# --- make every scalar weight its own dimension -----------------------
def accel_blocks(self, *_, **__):
    off  = provider_offset[id(self)]
    base = torch.arange(self.num_parameters(), device=device)
    yield dict(
        segments       = None,          # treat all segments together
        global_map     = off + base,
        analytic_map   = off + base,
        dimension_map  = None,          # << no pairing!
        weight         = 1.0,
    )

accel_adaptor.blocks = accel_blocks.__get__(accel_adaptor)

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
# 3.  time conveyor
# ---------------------------------------------------------------------
h = 1e-3
N = 20
lf_step   = LeapfrogStepAdaptor(vector_field, h)
ode_block = DynamicsSequentialAdaptor(*[lf_step]*N)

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
cfg   = nestynet.optimizer.LMConfig(verbose=False, iter_info=1,)
opt = nestynet.optimizer.Predictive_LM_Optimizer(
          model.parameters(recurse=False),
          res_train,
          cfg=cfg,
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