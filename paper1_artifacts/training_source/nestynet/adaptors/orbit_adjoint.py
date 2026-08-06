# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

import torch

from nestynet.adaptors import LAProvider, SegmentedAdaptor
from nestynet.optimizer.registry import provider_offset


class OrbitAdjointAdaptor3D(torch.nn.Module, LAProvider):
    """
    Differentiable orbit-averaged "Green's function" adaptor for a 3D density network ρ(x).

    **Purpose**
    Given a parametric density model ρ_θ(x) (e.g. a NestyNet segmented base model),
    this adaptor integrates test-particle orbits in the gravitational field generated
    by ρ_θ and returns the orbit-averaged occupancy of RBF "sensors" centered at K locations.
    It supplies linear-algebra hooks (JVP/VJP) so Gauss-Newton/LM optimizers can calibrate θ
    to match a target occupancy A*.

    **Physics**
    - Field discretization (quadrature over sample nodes ξ_m with weights w_m):
      q_m = ρ_θ(ξ_m) w_m.
      Acceleration at X ∈ ℝ³ (Plummer-like softening ε):
        a(X) = -G ∑_m q_m (X - ξ_m) / (‖X - ξ_m‖² + ε²)^{3/2}.
    - Orbits: leapfrog (kick-drift-kick) for J initial conditions (x₀ᵢ, v₀ᵢ),
      time step h, N steps, in double precision.
    - Occupancy (RBF with bandwidth σ, centers C_k):
        φ_k(x) = exp(-‖x - C_k‖² / (2 σ²)),
        A_k(θ) = (1/(J N)) ∑_{i=1..J} ∑_{n=0}^{N-1} φ_k(x_{i,n}).
      The residual used by LM is r_k = (A*_k - A_k(θ)).

    **Differentiation**
    - JVP (forward-mode): propagate a parameter-space tangent v through
      ρ → q → integrator linearization (tidal operator) → A, returning -dA (because r=y-A).
    - VJP (reverse-mode): backpropagate adjoints from A to q, then into ρ via the inner
      SegmentedAdaptor's VJP, returning -∂A/∂θ^T w.

    **Shapes**
    - xi: (M,3), wi: (M,), centers C: (K,3).
    - Training data item: z0=(x0,v0) with shape (J,6); y target occupancy shape (K,1) or (K,).
    - Forward returns A with shape (K,1).
    - JVP/VJP use the *local* parameterization of the wrapped segmented base model.

    **Performance notes**
    - Cost per cache/forward is O(J N M + J N K). Memory: O(J) for the orbit arrays.
    - Double precision is used for integrator stability; you can relax to float32 for speed
      at the expense of accuracy, depending on σ, ε, h, and N.

    Parameters
    ----------
    rho_net : NestyNet base model (e.g. "G_Model") or compatible
        The scalar density network ρ_θ(x) to be wrapped in a SegmentedAdaptor.
    xi : (M,3) tensor
        Quadrature nodes where ρ is evaluated to build q.
    wi : (M,) tensor
        Quadrature weights (e.g. box-sampling weights).
    centers : (K,3) tensor
        RBF sensor centers C_k.
    sigma : float
        RBF width σ.
    dt : float
        Leapfrog step size h.
    steps : int
        Number of steps N.
    G : float, default 1.0
        Gravitational constant (unit-agnostic).
    eps : float, default 1e-3
        Softening length ε.
    segments : Optional[1D tensor of ints]
        Active segment indices for the segmented base model.
    rho_transform : str, default "identity"
        Pointwise map applied to the raw density output before building nodal masses.
        Supported: {"identity", "softplus", "square", "abs"}.
    rho_beta : float, default 1.0
        Softplus sharpness when rho_transform="softplus" (ignored otherwise).
    profile_bins : int, default 0
        Number of radial bins for optional closed-loop profile matching.
        Set with profile_weight > 0 to enable.
    profile_weight : float, default 0.0
        Squared-loss weight λ for profile closure residuals.
    profile_r_max : Optional[float], default None
        Outer radius used to place profile bin centers. Defaults to max(||xi||).
    profile_sigma : Optional[float], default None
        Radial kernel width for soft bin assignment. Defaults to bin spacing.
    profile_eps : float, default 1e-12
        Numerical floor used in profile normalizations.
    mass_target : Optional[float], default None
        Target total gravitating mass used for absolute mass closure.
    mass_weight : float, default 0.0
        Squared-loss weight for the total-mass residual.

    Notes
    -----
    This adaptor exposes `base_model` and `_params_relocated_to_owner` so that the
    optimizer's parameter refresh machinery can *push* candidate parameter vectors
    all the way into the underlying segmented base model before any forward/adjoint call.
    """
    def __init__(
        self,
        rho_net,
        *,
        xi,
        wi,
        centers,
        sigma,
        dt,
        steps,
        G=1.0,
        eps=1e-3,
        segments=None,
        rho_transform: str = "identity",
        rho_beta: float = 1.0,
        profile_bins: int = 0,
        profile_weight: float = 0.0,
        profile_r_max: float | None = None,
        profile_sigma: float | None = None,
        profile_eps: float = 1e-12,
        mass_target: float | None = None,
        mass_weight: float = 0.0,
    ):
        super().__init__()
        self.rho = SegmentedAdaptor(rho_net, segments=segments)
        # Expose the wrapped base model to the optimizer's refresh/collect utilities:
        self.base_model = self.rho.base_model
        # Preserve the provider’s parameter-ordering contract (OSTP vs TSOP):
        self._params_relocated_to_owner = getattr(self.rho, "_params_relocated_to_owner", False)
        # Persistent tensors / scalars:
        self.register_buffer('xi', xi)          # (M,3)
        self.register_buffer('wi', wi)          # (M,)
        self.register_buffer('C', centers)      # (K,3)
        self.sigma = float(sigma)
        self.h = float(dt)
        self.N = int(steps)
        self.G = float(G)
        self.eps = float(eps)
        self.K_Green = centers.shape[0]
        self.rho_transform = str(rho_transform).strip().lower()
        self.rho_beta = float(rho_beta)
        if self.rho_transform not in ("identity", "softplus", "square", "abs"):
            raise ValueError(
                f"OrbitAdjointAdaptor3D: unknown rho_transform='{rho_transform}'. "
                "Expected one of {'identity','softplus','square','abs'}."
            )
        if self.rho_transform == "softplus" and self.rho_beta <= 0.0:
            raise ValueError("OrbitAdjointAdaptor3D: rho_beta must be > 0 for softplus transform.")

        # Optional closed-loop radial profile residuals:
        self.profile_bins = int(profile_bins)
        self.profile_weight = float(profile_weight)
        self.profile_scale = float(self.profile_weight ** 0.5) if self.profile_weight > 0.0 else 0.0
        self.profile_eps = float(profile_eps)
        self.profile_sigma = None if profile_sigma is None else float(profile_sigma)
        self.mass_target = None if mass_target is None else float(mass_target)
        self.mass_weight = float(mass_weight)
        self.mass_scale = float(self.mass_weight ** 0.5) if self.mass_weight > 0.0 else 0.0

        if self.profile_bins < 0:
            raise ValueError("OrbitAdjointAdaptor3D: profile_bins must be >= 0.")
        if self.profile_weight < 0.0:
            raise ValueError("OrbitAdjointAdaptor3D: profile_weight must be >= 0.")
        if self.mass_weight < 0.0:
            raise ValueError("OrbitAdjointAdaptor3D: mass_weight must be >= 0.")
        if self.mass_weight > 0.0 and self.mass_target is None:
            raise ValueError("OrbitAdjointAdaptor3D: mass_target must be provided when mass_weight > 0.")
        if self.profile_bins > 0 and self.profile_weight > 0.0:
            r_xi = torch.linalg.norm(xi, dim=-1)
            r_max = float(profile_r_max) if profile_r_max is not None else float(r_xi.max().item())
            if not torch.isfinite(torch.tensor(r_max)) or r_max <= 0.0:
                raise ValueError("OrbitAdjointAdaptor3D: profile_r_max must be finite and > 0.")
            dr = r_max / float(self.profile_bins)
            if self.profile_sigma is None:
                self.profile_sigma = dr
            if self.profile_sigma <= 0.0:
                raise ValueError("OrbitAdjointAdaptor3D: profile_sigma must be > 0.")
            pcent = torch.linspace(
                0.5 * dr,
                r_max - 0.5 * dr,
                self.profile_bins,
                device=xi.device,
                dtype=xi.dtype,
            )
            self.register_buffer('profile_centers', pcent)
            self.register_buffer('profile_kernel_xi', self._profile_soft_assign_from_r(r_xi))
        else:
            self.register_buffer('profile_centers', torch.empty(0, device=xi.device, dtype=xi.dtype))
            self.register_buffer('profile_kernel_xi', torch.empty(xi.shape[0], 0, device=xi.device, dtype=xi.dtype))
            if self.profile_sigma is None:
                self.profile_sigma = 1.0

    # --- bookkeeping API expected by the LM stack ---
    def num_parameters(self)->int: return self.rho.num_parameters()
    def n_outputs(self)->int:
        return (
            self.K_Green
            + (self.profile_bins if self._profile_enabled() else 0)
            + (1 if self._mass_enabled() else 0)
        )

    def _ensure_maps(self, device):
        """Ensure base model has global parameter maps for all segments (needed by block scheduling)."""
        base = self.rho.base_model; seg_all = torch.arange(base.num_segments, device=device)
        try: base.build_global_map_for_all_segments(seg_all, block_size=base.Psm)
        except TypeError:
            try: base.build_global_map_for_all_segments(seg_all, segment_block_size=base.Psm)
            except TypeError: base.build_global_map_for_all_segments(seg_all)
        return seg_all

    def blocks(self, block_size:int|None=None, shuffle:bool=False):
        """
        Yield LM parameter blocks aligned with the segmented base model.

        Returns dicts with fields:
          - segments: 1D tensor of segment ids in this block
          - global_map: slice indices into the *global* parameter vector
          - analytic_map, dimension_map: bookkeeping from the base model
          - weight: per-block weight (uniform here)
        """
        dev = self.xi.device; seg_all = self._ensure_maps(dev); base = self.rho.base_model
        if block_size is None: block_size = seg_all.numel() or 1
        off = provider_offset.get(id(self), 0)  # global offset assigned by the optimizer
        for s in range(0, seg_all.numel(), block_size):
            segs = seg_all[s:s+block_size]
            a,b,c,K_Green,ana,dim = base.block_indices_for_segments(segs.min().item(), segs.max().item()+1, segments=segs)
            yield dict(segments=segs, global_map=off+ana, analytic_map=off+ana, dimension_map=dim, weight=1.0, owner=id(self))

    def pre_block(self, block, *, theta=None):
        """Forward the per-block context to the inner segmented adaptor (allocates per-block caches)."""
        self.rho.pre_block(block, theta=theta)

    # --- physics helpers (vectorized over J orbits and M quadrature nodes) ---
    def _rbf(self, X):
        # φ_k(X) for all k: exp(-‖X - C_k‖² / (2 σ²)), X:(J,3) → (J,K)
        D = X[:,None,:] - self.C[None,:,:]
        return torch.exp(-0.5*(D*D).sum(-1)/(self.sigma*self.sigma))

    def _inv3_inv5(self, r2):
        # Return (1/r^3, 1/r^5) from r^2 (with softening already applied)
        inv1 = torch.rsqrt(r2); inv3 = inv1*inv1*inv1; inv5 = inv3*inv1*inv1; return inv3, inv5

    def _accel(self, X, q):
        # a(X) = -G ∑_m q_m (X - ξ_m)/‖X-ξ_m‖^3, with r^2 softened by ε^2
        R = X[:,None,:] - self.xi[None,:,:]                   # (J,M,3)
        r2 = (R*R).sum(-1).add_(self.eps*self.eps)            # (J,M)
        inv3,_ = self._inv3_inv5(r2)                          # (J,M)
        w = (-self.G) * q * inv3                              # (J,M)
        return (R * w[...,None]).sum(1)                       # (J,3)

    def _tidal_apply(self, X, U, q):
        # Apply the tidal tensor (Hessian action) at X to vector U:
        # T(X)[U] = -G ∑_m q_m ( U/‖r‖^3 - 3 (r·U) r / ‖r‖^5 )
        R = X[:,None,:]-self.xi[None,:,:]
        r2 = (R*R).sum(-1).add_(self.eps*self.eps)
        inv3,inv5 = self._inv3_inv5(r2)
        a = q*inv3; b = 3.0*q*inv5                            # (J,M)
        RU = (R*U[:,None,:]).sum(-1)                          # (J,M)
        term1 = U[:,None,:]*a[:,:,None]
        term2 = R*(b[:,:,None]*RU[:,:,None])
        return (term1-term2).sum(1)*(-self.G)                 # (J,3)

    def _accel_vjp_to_q(self, X, W):
        # VJP of a(X) w.r.t. q: given adjoint W on a(X), return ∂⟨W,a⟩/∂q (M,)
        R = X[:,None,:]-self.xi[None,:,:]; r2 = (R*R).sum(-1).add_(self.eps*self.eps)
        inv3,_ = self._inv3_inv5(r2)
        dot = (W[:,None,:]*R).sum(-1)                         # (J,M)
        return (-self.G)*(dot*inv3).sum(0)                    # (M,)

    def _rbf_gradx(self, X):
        # ∇_x φ_k(x) = -(x - C_k)/σ² * φ_k(x); return (J,K,3)
        D = X[:,None,:] - self.C[None,:,:]
        e = torch.exp(-0.5*(D*D).sum(-1)/(self.sigma*self.sigma))
        return -(D/(self.sigma*self.sigma)) * e[...,None]

    def _to_int(self, x): return int(x.item()) if torch.is_tensor(x) else int(x)

    def _profile_enabled(self):
        return (self.profile_bins > 0) and (self.profile_weight > 0.0)

    def _mass_enabled(self):
        return (self.mass_target is not None) and (self.mass_weight > 0.0)

    def _apply_rho_transform(self, rho_raw):
        """
        Transform raw density output to physical density and return pointwise slope.

        Returns
        -------
        rho : transformed density (M,)
        drho_draw : derivative d(rho)/d(rho_raw) (M,)
        """
        mode = self.rho_transform
        if mode == "identity":
            return rho_raw, torch.ones_like(rho_raw)
        if mode == "softplus":
            beta = self.rho_beta
            z = beta * rho_raw
            return torch.nn.functional.softplus(z) / beta, torch.sigmoid(z)
        if mode == "square":
            return rho_raw * rho_raw, 2.0 * rho_raw
        # mode == "abs"
        return torch.abs(rho_raw), torch.sign(rho_raw)

    def _profile_soft_assign_from_r(self, r):
        """
        Soft radial assignment weights over profile bins.

        Parameters
        ----------
        r : (T,) radius values

        Returns
        -------
        h : (T,B) soft assignment rows that sum to 1 over bins.
        """
        if not self._profile_enabled():
            return r.new_zeros(r.numel(), 0)
        z = (r[:, None] - self.profile_centers[None, :]) / self.profile_sigma
        return torch.softmax(-0.5 * z * z, dim=1)

    def _profile_soft_assign_with_dhdr(self, X):
        """
        Return soft radial assignment and d(h)/d(r) at positions X.

        Parameters
        ----------
        X : (T,3)

        Returns
        -------
        h : (T,B)
        dh_dr : (T,B)
        r : (T,)
        """
        if not self._profile_enabled():
            T = X.shape[0]
            z = X.new_zeros(T, 0)
            return z, z, X.new_zeros(T)
        r = torch.linalg.norm(X, dim=-1).clamp_min(self.profile_eps)
        h = self._profile_soft_assign_from_r(r)
        du_dr = -(r[:, None] - self.profile_centers[None, :]) / (self.profile_sigma * self.profile_sigma)
        mean_du = (h * du_dr).sum(dim=1, keepdim=True)
        dh_dr = h * (du_dr - mean_du)
        return h, dh_dr, r

    def _rho_profile(self, q):
        """
        Radial profile from gravitating nodal masses q (M,).
        Returns normalized profile fractions (sum≈1) and total mass.
        """
        if not self._profile_enabled():
            return q.new_zeros(0), q.new_tensor(1.0)
        B_rho = (q[:, None] * self.profile_kernel_xi).sum(0)  # (B,)
        M_rho = q.sum().clamp_min(self.profile_eps)
        return B_rho / M_rho, M_rho

    def _tracer_profile(self, x):
        """
        Radial tracer profile from trajectories x:(J,N+1,3), using samples n=0..N-1.
        """
        if not self._profile_enabled():
            return x.new_zeros(0)
        X = x[:, :self.N].reshape(-1, 3)
        h = self._profile_soft_assign_from_r(torch.linalg.norm(X, dim=-1).clamp_min(self.profile_eps))
        return h.mean(0)

    # --- cache/forward interface expected by ResidualsModule ---
    def build_cache(self, data, **kw):
        """
        Integrate orbits and assemble everything needed for residual/JVP/VJP.

        Returns a dict with keys:
          x,v : (J,N+1,3) trajectories, y : target occupancy (K,1) or (K,)
          A   : (K,) current model occupancy
          rho_cache : opaque cache from the inner segmented adaptor
          rhoM : (M,) nodal "masses" q = ρ(ξ)*w
          J,N,h : integers; O : total residual outputs
          S,Pseg,P_local : parameter map info for local Jacobian sizing
          SegmentedModel : True (flag for LM utilities)
        """
        z0, y, *_ = data; x0,zv = z0[...,:3], z0[...,3:]
        dev = x0.device
        segs = kw.get('segments', None)
        dc = self.rho.build_cache((self.xi, torch.zeros_like(self.xi[:,:1])), segments=segs)
        rho_raw = dc['f'].squeeze(-1)                         # (M,)
        rho_phys, rho_slope = self._apply_rho_transform(rho_raw)
        rhoM = rho_phys * self.wi                             # (M,)
        J = x0.shape[0]; h = self.h; N = self.N
        x = torch.empty(J,N+1,3,device=dev,dtype=torch.float64); v = torch.empty_like(x)
        x[:,0] = x0; v[:,0] = zv
        for n in range(N):
            a0 = self._accel(x[:,n], rhoM); vhalf = v[:,n]+0.5*h*a0
            x[:,n+1] = x[:,n]+h*vhalf; a1 = self._accel(x[:,n+1], rhoM); v[:,n+1] = vhalf+0.5*h*a1
        A = torch.zeros(self.K_Green,device=dev,dtype=torch.float64)
        for n in range(N): A += self._rbf(x[:,n]).sum(0)
        A = A/(J*N)

        profile_P_rho = profile_P_tr = profile_r = profile_M_rho = None
        if self._profile_enabled():
            profile_P_rho, profile_M_rho = self._rho_profile(rhoM)    # (B,), scalar
            profile_P_tr = self._tracer_profile(x)                    # (B,)
            profile_r = self.profile_scale * (profile_P_rho - profile_P_tr)

        mass_pred = profile_M_rho if profile_M_rho is not None else rhoM.sum()
        mass_r = None
        if self._mass_enabled():
            mass_r = self.mass_scale * (self.mass_target - mass_pred)

        # Parameter-map sizing for local Jacobian shapes (robust across base-model variants):
        S = dc.get('S', None); Pseg = dc.get('Pseg', None)
        if S is None and isinstance(dc, dict): S = dc.get('S', None)
        if Pseg is None and isinstance(dc, dict): Pseg = dc.get('Pseg', None)
        if isinstance(Pseg, int): P_local = self._to_int(S) * Pseg
        elif torch.is_tensor(Pseg): P_local = self._to_int(S) * self._to_int(Pseg) if Pseg.dim()==0 else int(Pseg.sum().item())
        elif isinstance(Pseg, (list, tuple)): P_local = sum(self._to_int(x) for x in Pseg)
        else: P_local = self.rho.num_parameters()

        return dict(
            x=x, v=v, y=y, A=A, rho_cache=dc, rhoM=rhoM, rho_slope=rho_slope, J=J, N=N, h=h,
            profile_P_rho=profile_P_rho, profile_P_tr=profile_P_tr, profile_M_rho=profile_M_rho, profile_r=profile_r,
            mass_pred=mass_pred, mass_r=mass_r,
            S=S, Pseg=Pseg, P_local=P_local, O=self.n_outputs(), SegmentedModel=True
        )

    def forward(self, x, cache=None):
        """Compute A(θ) (K,1). Uses cache if provided; otherwise integrates afresh from x=(J,6)."""
        if cache is not None:
            return cache['A'].unsqueeze(-1) if cache['A'].ndim==1 else cache['A']
        z0 = x; x0,zv = z0[...,:3], z0[...,3:]; dev = x0.device; J = x0.shape[0]; h = self.h; N = self.N
        rho_raw = self.rho.base_model(self.xi).squeeze(-1)
        rho_phys, _ = self._apply_rho_transform(rho_raw)
        q = rho_phys * self.wi
        X = torch.empty(J,N+1,3,device=dev,dtype=torch.float64); V = torch.empty_like(X)
        X[:,0]=x0; V[:,0]=zv
        for n in range(N):
            a0=self._accel(X[:,n],q); vh=V[:,n]+0.5*h*a0; X[:,n+1]=X[:,n]+h*vh; a1=self._accel(X[:,n+1],q); V[:,n+1]=vh+0.5*h*a1
        A=torch.zeros(self.K_Green,device=dev,dtype=torch.float64)
        for n in range(N): A+=self._rbf(X[:,n]).sum(0)
        return (A/(J*N)).unsqueeze(-1)

    # --- residuals API (LM) ---
    def residuals(self, cache, data, track_grad=False):
        """Return concatenated residuals: occupancy mismatch and optional profile closure."""
        r_occ = cache['y'] - self.forward(None, cache)
        if not self._profile_enabled():
            r = r_occ
        else:
            r_prof = cache['profile_r']  # (B,)
            if r_occ.ndim == 2:
                r_prof = r_prof.unsqueeze(-1)
            r = torch.cat((r_occ, r_prof), dim=0)
        if self._mass_enabled():
            r_mass = cache['mass_r']
            if r.ndim == 2:
                r_mass = r_mass.reshape(1, 1)
            else:
                r_mass = r_mass.reshape(1)
            r = torch.cat((r, r_mass), dim=0)
        return r if track_grad else r.detach()

    def residuals_lm(self, _p, model_fn, data, track_grad=False):
        """Default LS residual: r = y - model_fn(x). Provided for optimizer compatibility."""
        x, y = data
        with torch.set_grad_enabled(track_grad):
            r = y - model_fn(x)
        return r if track_grad else r.detach()

    # --- linear algebra: JVP/VJP, diag(JᵀJ), dense(JᵀJ) ---
    def jvp(self, cache, v, out_dim=None):
        """
        Forward-mode JVP: given parameter-space tangent v (local to this adaptor),
        integrate the variational dynamics and return residual-space directional
        derivatives. With profile closure enabled this returns:
            concat(-dA, dR_profile).
        If mass closure is also enabled, append dR_mass.

        The linearized dynamics advance (dx,dv) using the tidal operator T(X)[·]
        and the direct forcing due to dq (from dρ at ξ_m): da = a_x dx + a_q dq.
        """
        P = self._local_P(cache)
        if v.numel() != P: raise RuntimeError(f"OrbitAdjointAdaptor3D.jvp: expected v.size={P}, got {v.numel()}")
        # self.rho exposes residual-semantics linear ops (r = y - rho), so its jvp
        # returns -d(rho). For orbit dynamics we need the forward tangent d(rho).
        d_rho_raw = -self.rho.jvp(cache['rho_cache'], v, out_dim=0).squeeze(-1)  # (M,)
        rho_slope = cache.get('rho_slope', None)
        if rho_slope is None:
            # Backward compatibility with older caches.
            rho_slope = torch.ones_like(d_rho_raw)
        d_rho = rho_slope * d_rho_raw
        dq = d_rho * self.wi                                             # (M,)
        x = cache['x']; J,N,h = cache['J'], cache['N'], cache['h']; rhoM = cache['rhoM']
        dx = torch.zeros(J,3,device=x.device,dtype=torch.float64); dv = torch.zeros_like(dx)
        dA = torch.zeros(self.K_Green,device=x.device,dtype=torch.float64)
        dP_tr = torch.zeros(self.profile_bins, device=x.device, dtype=torch.float64) if self._profile_enabled() else None
        for n in range(N):
            Ta = self._tidal_apply(x[:,n], dx, rhoM)    # a_x dx
            da0 = self._accel(x[:,n], dq)               # a_q dq
            dvh = dv + 0.5*h*(Ta+da0); dxn = dx + h*dvh
            Ta1 = self._tidal_apply(x[:,n+1], dxn, rhoM); da1 = self._accel(x[:,n+1], dq)
            dvn = dvh + 0.5*h*(Ta1+da1)
            Gx = self._rbf_gradx(x[:,n])                # (J,K,3)
            dA += ((Gx * dx[:,None,:]).sum(-1)).sum(0)  # accumulate ∑_i ∇φ_k(x_{i,n})·dx_{i,n}
            if self._profile_enabled():
                _, dh_dr, rn = self._profile_soft_assign_with_dhdr(x[:, n])  # (J,B), (J,B), (J,)
                dr = (x[:, n] * dx).sum(-1) / rn                              # (J,)
                dP_tr += (dh_dr * dr[:, None]).sum(0)
            dx, dv = dxn, dvn
        dA = dA/(cache['J']*cache['N'])
        parts = [-dA]

        dM_rho = dq.sum()

        if self._profile_enabled():
            dP_tr = dP_tr / (cache['J'] * cache['N'])
            M_rho = cache['profile_M_rho']
            P_rho = cache['profile_P_rho']
            dB_rho = (dq[:, None] * self.profile_kernel_xi).sum(0)
            dP_rho = (dB_rho - P_rho * dM_rho) / M_rho
            dR_prof = self.profile_scale * (dP_rho - dP_tr)
            parts.append(dR_prof)
        if self._mass_enabled():
            dR_mass = -self.mass_scale * dM_rho
            parts.append(dR_mass.reshape(1))

        jv = torch.cat(parts, dim=0)
        return jv.unsqueeze(-1) if out_dim is None else jv

    def vjp(self, cache, w, out_dim=None, **kw):
        """
        Reverse-mode VJP: given residual-space weights w, backprop to parameters.
        Returns J_r^T w, where r contains occupancy mismatch and optional profile
        and mass closure residuals.

        Backprop sketch:
          (1) Run the adjoint of leapfrog to accumulate adjoints on accelerations at times t.
          (2) Convert adjoints on a(X) at each time into a contribution to q via VJP(a wrt q).
          (3) Push accumulated w_q back to ρ via the inner SegmentedAdaptor's VJP.
        """
        w = w.reshape(-1)
        if self._profile_enabled() or self._mass_enabled():
            K = self.K_Green
            if w.numel() < K:
                raise RuntimeError(
                    f"OrbitAdjointAdaptor3D.vjp: expected w.size >= {K}, got {w.numel()}"
                )
            total = self.n_outputs()
            if w.numel() > total:
                raise RuntimeError(
                    f"OrbitAdjointAdaptor3D.vjp: expected w.size <= {total}, got {w.numel()}"
                )
            cursor = K
            w_occ = w[:K]
            if self._profile_enabled():
                B = self.profile_bins
                if w.numel() >= cursor + B:
                    w_prof = w[cursor:cursor + B]
                    cursor += B
                else:
                    # Compatibility path for callers that only pass occupancy (or occupancy+mass) weights.
                    w_prof = w.new_zeros(B)
            else:
                w_prof = None
            if self._mass_enabled():
                if w.numel() >= cursor + 1:
                    w_mass = w[cursor]
                    cursor += 1
                else:
                    w_mass = w.new_zeros(())
            else:
                w_mass = None
            if cursor != w.numel():
                raise RuntimeError(
                    f"OrbitAdjointAdaptor3D.vjp: could not parse w (size={w.numel()}, expected={total})"
                )
        else:
            w_occ = w
            w_prof = None
            w_mass = None
        x = cache['x']; J,N,h = cache['J'], cache['N'], cache['h']; rhoM = cache['rhoM']; dev = x.device
        px = torch.zeros(J,3,device=dev,dtype=torch.float64)  # adjoint on positions
        pv = torch.zeros_like(px)                             # adjoint on velocities
        Wa = [torch.zeros(J,3,device=dev,dtype=torch.float64) for _ in range(N+1)]  # adjoints on a at t
        for n in range(N-1, -1, -1):
            a2 = self._tidal_apply(x[:,n+1], pv, rhoM)  # adjoint through a(x_{n+1})
            Wa[n+1] += 0.5*h*pv; px = px + 0.5*h*a2
            pvh = pv + h*px
            a1 = self._tidal_apply(x[:,n], pvh, rhoM)
            Wa[n] += 0.5*h*pvh; px = px + 0.5*h*a1; pv = pvh
            Gx = self._rbf_gradx(x[:,n])               # (J,K,3)
            px = px + (Gx * w_occ[None,:,None]).sum(1)/(J*N)
            if self._profile_enabled():
                _, dh_dr, rn = self._profile_soft_assign_with_dhdr(x[:, n])    # (J,B), (J,B), (J,)
                coeff = (dh_dr * (self.profile_scale * w_prof)[None, :]).sum(1) / (J * N)  # (J,)
                px = px + (x[:, n] / rn[:, None]) * coeff[:, None]
        Wa = torch.stack(Wa, 1)                         # (J,N+1,3)
        wq = torch.zeros_like(self.wi)
        for t in range(N+1): wq += self._accel_vjp_to_q(x[:,t], Wa[:,t])  # (M,)
        if self._profile_enabled():
            P_rho = cache['profile_P_rho']                         # (B,)
            M_rho = cache['profile_M_rho']                         # scalar
            wq += ((self.profile_kernel_xi - P_rho[None, :]) * ((self.profile_scale * w_prof)[None, :] / M_rho)).sum(1)
        if self._mass_enabled():
            wq += (-self.mass_scale * w_mass)
        wrho = (wq * self.wi)                          # (M,)
        rho_slope = cache.get('rho_slope', None)
        if rho_slope is not None:
            wrho = wrho * rho_slope
        wrho = wrho.unsqueeze(-1)                      # (M,1)
        # self.rho.vjp already returns residual-semantics: -(d(rho)/dtheta)^T wrho.
        # This is exactly the required sign for orbit residuals r = y - A(theta).
        g = self.rho.vjp(cache['rho_cache'], wrho, out_dim=0)
        return g

    # --- Jacobian utilities (mostly for diagnostics / mat-free LM) ---
    def _local_P(self, cache):
        """Infer the local parameter count P (robust across base-model variants)."""
        if 'P_local' in cache: return int(cache['P_local'])
        Pseg = cache.get('Pseg', None)
        if Pseg is None and isinstance(cache.get('rho_cache', None), dict):
            Pseg = cache['rho_cache'].get('Pseg', None)
        S = cache.get('S', cache.get('rho_cache', {}).get('S', 1))
        try:
            if isinstance(Pseg, int): return self._to_int(S) * int(Pseg)
            if torch.is_tensor(Pseg): return (self._to_int(S) * self._to_int(Pseg)) if Pseg.dim()==0 else int(Pseg.sum().item())
            if isinstance(Pseg, (list, tuple)): return sum(self._to_int(x) for x in Pseg)
            return self.rho.num_parameters()
        except Exception:
            return self.rho.num_parameters()

    def _jacobian(self, cache, out_dim=None):
        """Explicit dense J via repeated JVPs (debug / small problems)."""
        P = self._local_P(cache)
        O = self.n_outputs()
        if P==0:
            z = cache['x']; return z.new_zeros(O,1,0) if out_dim is None else z.new_zeros(O,0)
        cols = []
        for p in range(P):
            v = torch.zeros(P,device=self.xi.device,dtype=torch.float64); v[p]=1.0
            cols.append(self.jvp(cache, v))             # (O,1)
        J = torch.stack(cols,-1)                        # (O,1,P)
        return J if out_dim is None else J.squeeze(1)  # (O,P)

    def diag(self, cache, out_dim=None):
        """Return diag(JᵀJ) cheaply (used for LM damping heuristics and diagnostics)."""
        J = self._jacobian(cache, out_dim=out_dim)
        if J.numel()==0: return J.new_zeros(J.size(-1))
        Jf = J.reshape(-1,J.size(-1))
        return (Jf*Jf).sum(0)

    def dense(self, cache, out_dim=None):
        """Return dense JᵀJ (small problems only)."""
        P = self._local_P(cache)
        if P==0:
            t = cache['x']; return t.new_zeros(0,0)
        J = self._jacobian(cache, out_dim=out_dim)
        Jf = J.reshape(-1,P) if out_dim is None else J
        return Jf.T @ Jf
