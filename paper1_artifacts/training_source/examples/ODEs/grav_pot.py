# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""
Gravitational potential recovery with DynamicsSequentialAdaptor.

This script is intentionally configured for a physically meaningful fit:
- Multi-step supervision by default (N_steps > 1)
- Diverse (non-circular) orbit initial conditions
- Post-training diagnostics that check force/potential quality and rollout drift
- Defaults prioritize accuracy over runtime
"""

import math
import os
import sys

import torch
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

import nestynet
from nestynet.adaptors import (
    DynamicsSequentialAdaptor,
    LeapfrogStepAdaptor,
    SegmentedAdaptor,
)
from nestynet.optimizer import LMConfig, Predictive_LM_Optimizer, ResidualsModule


def configure_runtime_caches():
    cache_root = os.path.join(os.path.dirname(__file__), ".runtime_cache")
    mpl_dir = os.path.join(cache_root, "mpl")
    xdg_dir = os.path.join(cache_root, "xdg")
    os.makedirs(mpl_dir, exist_ok=True)
    os.makedirs(xdg_dir, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", mpl_dir)
    os.environ.setdefault("XDG_CACHE_HOME", xdg_dir)


configure_runtime_caches()

try:
    import matplotlib.pyplot as plt
except Exception as exc:  # pragma: no cover - optional dependency handling
    plt = None
    PLOT_IMPORT_ERROR = exc
else:
    PLOT_IMPORT_ERROR = None

torch.set_default_dtype(torch.float64)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def getenv_int(name, default):
    return int(os.environ.get(name, str(default)))


def getenv_float(name, default):
    return float(os.environ.get(name, str(default)))


# ══════════════════════════════════════════════════════════════════════════════
# 0. Problem setup (env-overridable)
# ══════════════════════════════════════════════════════════════════════════════
G_true = getenv_float("GRAV_G", 1.0)
dt_data = getenv_float("GRAV_DT_DATA", 5e-5)   # fine-step teacher
dt_model = getenv_float("GRAV_DT_MODEL", 3e-3)  # leapfrog step size
N_steps = getenv_int("GRAV_STEPS", 10)         # final horizon per training sample
N_train = getenv_int("GRAV_NTRAIN", 1024)
N_val = getenv_int("GRAV_NVAL", 256)
batch_size = getenv_int("GRAV_BATCH_SIZE", N_train)
num_segments = getenv_int("GRAV_NUM_SEGMENTS", 12)
model_scale = getenv_float("GRAV_MODEL_SCALE", 0.10)
phase_max_iter = getenv_int("GRAV_PHASE_MAX_ITER", 120)
max_lam_cap_rejects = getenv_int("GRAV_MAX_LAM_CAP_REJECTS", 60)
phase_accept_ratio = getenv_float("GRAV_PHASE_ACCEPT_RATIO", 1.5)
use_zero_anchor_model = os.environ.get("GRAV_USE_G_ZERO_ANCHOR", "1") == "1"
g_model_name = "G_Model_ZeroAtOrigin" if use_zero_anchor_model else "G_Model"
r_min = getenv_float("GRAV_R_MIN", 0.6)
r_max = getenv_float("GRAV_R_MAX", 1.6)
tangential_jitter = getenv_float("GRAV_TANGENTIAL_JITTER", 0.35)
radial_jitter = getenv_float("GRAV_RADIAL_JITTER", 0.25)
rollout_steps = getenv_int("GRAV_ROLLOUT_STEPS", 60)
plot_orbits = getenv_float("GRAV_PLOT_ORBITS", 1.5)
plot_steps_cap = getenv_int("GRAV_PLOT_STEPS_CAP", 4000)
seed_model = getenv_int("GRAV_SEED_MODEL", 11)
seed_data = getenv_int("GRAV_SEED_DATA", 42)
step_schedule_env = os.environ.get("GRAV_STEP_SCHEDULE", "")
r_soft = getenv_float("GRAV_R_SOFT", 1e-9)
plot_path = os.environ.get(
    "GRAV_PLOT_PATH",
    os.path.join(os.path.dirname(__file__), "grav_pot_diagnostics.png"),
)
show_plot = os.environ.get("GRAV_SHOW_PLOT", "0") == "1"

if N_steps < 2:
    raise ValueError("GRAV_STEPS must be >= 2 for meaningful potential recovery.")
if dt_model <= 0.0 or dt_data <= 0.0:
    raise ValueError("GRAV_DT_MODEL and GRAV_DT_DATA must be > 0.")
if r_min <= 0.0 or r_max <= r_min:
    raise ValueError("Require 0 < GRAV_R_MIN < GRAV_R_MAX.")
if phase_accept_ratio <= 0.0:
    raise ValueError("GRAV_PHASE_ACCEPT_RATIO must be > 0.")

teacher_sub_steps = max(1, int(round(dt_model / dt_data)))


def make_step_schedule(final_steps, schedule_env):
    if schedule_env.strip():
        vals = [int(s.strip()) for s in schedule_env.split(",") if s.strip()]
        if not vals:
            raise ValueError("GRAV_STEP_SCHEDULE was provided but empty after parsing.")
        vals = sorted(set(vals))
        if vals[-1] != final_steps:
            vals.append(final_steps)
        return vals

    schedule = [1]
    k = 1
    while k < final_steps:
        k = min(final_steps, 2 * k)
        if k != schedule[-1]:
            schedule.append(k)
    return schedule


step_schedule = make_step_schedule(N_steps, step_schedule_env)
if step_schedule[0] != 1:
    step_schedule = [1] + step_schedule
if step_schedule[-1] != N_steps:
    step_schedule.append(N_steps)
step_schedule = sorted(set(step_schedule))

if len(step_schedule) < 2:
    raise ValueError("Step schedule must include at least one curriculum transition.")

print(f"Using device: {device}")
print("-" * 60)
print("Gravitational potential recovery demo")
print(f"True potential: V(r) = -{G_true}/r")
print(f"dt_model = {dt_model}")
print(f"N_steps (training horizon) = {N_steps}")
print(f"teacher sub-steps per model step = {teacher_sub_steps}")
print(f"Training samples = {N_train}, validation samples = {N_val}")
print(f"num_segments = {num_segments}, model_scale = {model_scale}")
print(f"base potential model = {g_model_name}")
print(f"r range = [{r_min}, {r_max}]")
print(f"radial softening r_soft = {r_soft}")
print(f"eval rollout steps = {rollout_steps}")
print(f"plot orbits target = {plot_orbits}, plot_steps_cap = {plot_steps_cap}")
print(f"step curriculum = {step_schedule}")
print(f"phase_max_iter = {phase_max_iter}, phase_accept_ratio = {phase_accept_ratio}")
print("-" * 60)


def true_acc(pos):
    """Gravitational acceleration: a = -G * r / |r|^3."""
    r2 = pos.pow(2).sum(-1, keepdim=True).clamp_min(1e-12)
    return -G_true * pos / (r2 * torch.sqrt(r2))


COEF = [
    0.5153528374311229364,
    -0.085782019412973646,
    0.4415830236164665242,
    0.1288461583653841854,
]


def propagate_suzuki(z, dt, sub):
    """High-order symplectic reference propagator."""
    h = dt / float(sub)
    z = z.clone()
    for _ in range(sub):
        for c in COEF:
            p, v = z[..., :2], z[..., 2:]
            v = v + 0.5 * c * h * true_acc(p)
            p = p + c * h * v
            v = v + 0.5 * c * h * true_acc(p)
            z = torch.cat((p, v), -1)
    return z


def true_multi_step(z, n_steps):
    for _ in range(n_steps):
        z = propagate_suzuki(z, dt_model, teacher_sub_steps)
    return z


@torch.no_grad()
def rollout_true(z0, n_steps):
    z = z0.clone()
    seq = [z.clone()]
    for _ in range(n_steps):
        z = propagate_suzuki(z, dt_model, teacher_sub_steps)
        seq.append(z.clone())
    return torch.stack(seq, dim=1)


@torch.no_grad()
def rollout_model(step_model, z0, n_steps):
    z = z0.clone()
    seq = [z.clone()]
    for _ in range(n_steps):
        z = step_model(z)
        seq.append(z.clone())
    return torch.stack(seq, dim=1)


def sample_ic(N):
    """
    Sample diverse bounded orbits:
    - radius in [r_min, r_max]
    - tangential speed near circular value
    - moderate radial component
    """
    r = torch.empty(N, dtype=torch.float64, device=device).uniform_(r_min, r_max)
    phi = torch.empty(N, dtype=torch.float64, device=device).uniform_(0.0, 2.0 * math.pi)

    er = torch.stack((torch.cos(phi), torch.sin(phi)), dim=1)
    et = torch.stack((-torch.sin(phi), torch.cos(phi)), dim=1)
    pos = r.unsqueeze(1) * er

    v_circ = torch.sqrt(G_true / r)
    vt = v_circ * (
        1.0 + torch.empty(N, dtype=torch.float64, device=device).uniform_(
            -tangential_jitter, tangential_jitter
        )
    )
    vr = v_circ * torch.empty(N, dtype=torch.float64, device=device).uniform_(
        -radial_jitter, radial_jitter
    )
    vel = vt.unsqueeze(1) * et + vr.unsqueeze(1) * er
    return torch.cat((pos, vel), dim=1)


def kepler_energy(z):
    r = torch.sqrt((z[..., :2] ** 2).sum(-1).clamp_min(1e-12))
    v2 = (z[..., 2:] ** 2).sum(-1)
    return 0.5 * v2 - G_true / r


def fit_force_diagnostics(pot_provider, n_pts=4096):
    torch.manual_seed(123)
    rr = torch.empty(n_pts, dtype=torch.float64, device=device).uniform_(r_min, r_max)
    th = torch.empty(n_pts, dtype=torch.float64, device=device).uniform_(0.0, 2.0 * math.pi)
    q = torch.stack((rr * torch.cos(th), rr * torch.sin(th)), dim=1)

    with torch.no_grad():
        c = pot_provider.build_cache(
            (q, torch.zeros(n_pts, 1, dtype=torch.float64, device=device))
        )
        dV = pot_provider.grad(c).squeeze(1)
        a_pred = -dV
        a_true = true_acc(q)

        V_pred = pot_provider(q).squeeze(-1)
        V_true = -G_true / torch.sqrt((q * q).sum(-1))
        V_pred_c = V_pred - V_pred.mean()
        V_true_c = V_true - V_true.mean()

        force_mse = ((a_pred - a_true) ** 2).mean().item()
        force_rel = (
            torch.norm(a_pred - a_true, dim=1) / (torch.norm(a_true, dim=1) + 1e-12)
        ).mean().item()
        V_centered_mse = ((V_pred_c - V_true_c) ** 2).mean().item()

    return force_mse, force_rel, V_centered_mse


def radial_force_profile(pot_provider, r_values, n_theta=360):
    th = torch.linspace(0.0, 2.0 * math.pi, n_theta + 1, dtype=torch.float64, device=device)[:-1]
    er = torch.stack((torch.cos(th), torch.sin(th)), dim=1)
    means = []
    stds = []

    with torch.no_grad():
        for rv in r_values:
            q = rv * er
            c = pot_provider.build_cache(
                (q, torch.zeros(q.size(0), 1, dtype=torch.float64, device=device))
            )
            dV = pot_provider.grad(c).squeeze(1)
            a = -dV
            a_r = -(a * er).sum(dim=1)
            means.append(a_r.mean())
            stds.append(a_r.std())

    return torch.stack(means), torch.stack(stds)


def clone_state(module):
    return {k: v.detach().clone() for k, v in module.state_dict().items()}


def restore_state(module, snapshot):
    module.load_state_dict(snapshot, strict=True)


class RadialPotentialAdaptor(torch.nn.Module):
    """
    Wrap a 1D radial potential V(r) into a 2D central potential V(x,y)=V(||q||).
    Provides exact analytic grad/Hessian and parameter Jacobians for LeapfrogStepAdaptor.
    """

    def __init__(self, radial_provider, *, r_soft=1e-9):
        super().__init__()
        self.radial = radial_provider
        self.pot = radial_provider  # alias to help adaptor traversal find SegmentedAdaptor
        self.r_soft = float(r_soft)
        self.segments = getattr(radial_provider, "segments", None)

    def num_parameters(self):
        return int(self.radial.num_parameters())

    def parameters(self, *a, **k):
        return self.radial.parameters(*a, **k)

    def named_parameters(self, *a, **k):
        return self.radial.named_parameters(*a, **k)

    def named_buffers(self, *a, **k):
        return self.radial.named_buffers(*a, **k)

    def blocks(self, *a, **k):
        for blk in self.radial.blocks(*a, **k):
            out = dict(blk)
            out["owner"] = id(self)
            yield out

    def pre_block(self, theta, **kw):
        if hasattr(self.radial, "pre_block"):
            return self.radial.pre_block(theta, **kw)
        return None

    def _radius(self, q):
        return torch.sqrt((q * q).sum(dim=1, keepdim=True) + self.r_soft * self.r_soft)

    @staticmethod
    def _ostp_cols_to_tsop(J, provider):
        bm = getattr(provider, "base_model", None)
        idx = getattr(bm, "all_global_map", None)
        if idx is None:
            return J
        inv = torch.argsort(idx)
        return J[..., inv]

    def _build_radial_cache(self, q):
        r = self._radius(q)
        y0 = torch.zeros(r.size(0), 1, dtype=q.dtype, device=q.device)
        cr = self.radial.build_cache((r, y0))
        return r, cr

    def forward(self, q):
        r = self._radius(q)
        return self.radial(r)

    def build_cache(self, data, **kw):
        q, y = data
        r, cr = self._build_radial_cache(q)
        V = cr.get("f", self.radial(r))
        cache = {
            "x": q,
            "y": y,
            "f": V,
            "r": y - V,
            "radii": r,
            "cache_r": cr,
        }
        for k in ("SegmentedModel", "segments", "S", "Pseg", "OSTP", "TSOP", "segment_offsets"):
            if k in cr:
                cache[k] = cr[k]
        if "segments" not in cache:
            cache["segments"] = self.segments
        if "S" not in cache:
            if self.segments is None:
                ns = getattr(self.radial.base_model, "num_segments", None)
                cache["S"] = int(ns) if ns is not None else 1
            else:
                cache["S"] = int(self.segments.numel()) if torch.is_tensor(self.segments) else len(self.segments)
        if "Pseg" not in cache:
            cache["Pseg"] = self.num_parameters() // max(1, int(cache["S"]))
        if "SegmentedModel" not in cache:
            cache["SegmentedModel"] = True
        return cache

    def grad(self, cache_or_x):
        if isinstance(cache_or_x, dict):
            q = cache_or_x["x"]
            r = cache_or_x.get("radii")
            cr = cache_or_x.get("cache_r")
            if r is None or cr is None:
                r, cr = self._build_radial_cache(q)
        else:
            q = cache_or_x
            r, cr = self._build_radial_cache(q)

        dVdr = self.radial.grad(cr).squeeze(1).squeeze(-1)  # [B]
        e = q / r
        g = dVdr.unsqueeze(1) * e
        return g.unsqueeze(1)  # [B,1,2]

    def grad_grad(self, cache_or_x):
        if isinstance(cache_or_x, dict):
            q = cache_or_x["x"]
            r = cache_or_x.get("radii")
            cr = cache_or_x.get("cache_r")
            if r is None or cr is None:
                r, cr = self._build_radial_cache(q)
        else:
            q = cache_or_x
            r, cr = self._build_radial_cache(q)

        dVdr = self.radial.grad(cr).squeeze(1).squeeze(-1)  # [B]
        d2Vdr2 = self.radial.grad_grad(cr).squeeze(1).squeeze(-1).squeeze(-1)  # [B]

        B = q.size(0)
        I = torch.eye(2, dtype=q.dtype, device=q.device).unsqueeze(0).expand(B, 2, 2)
        e = q / r
        ee = torch.einsum("bi,bj->bij", e, e)
        Hr = (I - ee) / r.unsqueeze(-1)
        H = d2Vdr2.view(B, 1, 1) * ee + dVdr.view(B, 1, 1) * Hr
        return H.unsqueeze(1)  # [B,1,2,2]

    def grad_analytic_jacobian(self, cache_or_x, segments=None):
        if isinstance(cache_or_x, dict):
            q = cache_or_x["x"]
            r = cache_or_x.get("radii")
            cr = cache_or_x.get("cache_r")
            if r is None or cr is None:
                r, cr = self._build_radial_cache(q)
        else:
            q = cache_or_x
            r, cr = self._build_radial_cache(q)

        Jr = self.radial.grad_analytic_jacobian(cr, segments)
        Jr = self._ostp_cols_to_tsop(Jr, self.radial)
        if Jr.dim() == 4:
            d_dVdr = Jr[:, 0, 0, :]  # [B,P]
        elif Jr.dim() == 3:
            d_dVdr = Jr[:, 0, :]     # [B,P]
        else:
            raise ValueError(f"Unexpected radial Jacobian shape: {tuple(Jr.shape)}")

        B, P = d_dVdr.shape
        e = q / r
        J = q.new_zeros(B, 1, 2, P)
        J[:, 0, 0, :] = d_dVdr * e[:, 0:1]
        J[:, 0, 1, :] = d_dVdr * e[:, 1:2]
        return J


# ══════════════════════════════════════════════════════════════════════════════
# 1. Build segmented potential network
# ══════════════════════════════════════════════════════════════════════════════
torch.manual_seed(seed_model)
net = nestynet.nets.NestyNet_Model(
    g_model_name,
    Nout_size=1,
    Nx_size=1,
    num_segments=num_segments,
    model_scale=model_scale,
    dtype=torch.float64,
    device=device,
).to(device)
pot_r = SegmentedAdaptor(net, segments=torch.arange(num_segments, device=device))
pot = RadialPotentialAdaptor(pot_r, r_soft=r_soft)
print(f"Radial potential network parameters: {pot.num_parameters()}")

# ══════════════════════════════════════════════════════════════════════════════
# 2. Build dynamics chain
# ══════════════════════════════════════════════════════════════════════════════
one_step_model = LeapfrogStepAdaptor(pot, dt_model, trainable=True)


def make_chain_model(n_steps):
    stages = [LeapfrogStepAdaptor(pot, dt_model, trainable=(i == 0)) for i in range(n_steps)]
    return DynamicsSequentialAdaptor(*stages)


model = make_chain_model(N_steps)
print(f"Total trainable parameters = {model.num_parameters()}")
print(f"Final-horizon model structure: {model}")
print("-" * 60)

# ══════════════════════════════════════════════════════════════════════════════
# 3. Generate synthetic data
# ══════════════════════════════════════════════════════════════════════════════
torch.manual_seed(seed_data)
z0_train = sample_ic(N_train)
z0_val = sample_ic(N_val)
zT_train_by_steps = {k: true_multi_step(z0_train, k) for k in step_schedule}
zT_val_by_steps = {k: true_multi_step(z0_val, k) for k in step_schedule}

print(
    f"Train z0 shape: {z0_train.shape}, final target shape: {zT_train_by_steps[N_steps].shape}"
)
print(f"Val z0 shape:   {z0_val.shape}, final target shape:   {zT_val_by_steps[N_steps].shape}")
print("-" * 60)

# ══════════════════════════════════════════════════════════════════════════════
# 4. Curriculum optimization
# ══════════════════════════════════════════════════════════════════════════════
print("Starting curriculum optimization...")
print("=" * 60)

accepted_steps = 1
for i_phase, k_phase in enumerate(step_schedule):
    model_phase = make_chain_model(k_phase)
    with torch.no_grad():
        mse_before = ((model_phase(z0_val) - zT_val_by_steps[k_phase]) ** 2).mean().item()
    param_snapshot = clone_state(pot)

    loader_phase = DataLoader(
        TensorDataset(z0_train, zT_train_by_steps[k_phase]),
        batch_size=min(batch_size, N_train),
        shuffle=True,
    )
    resmods_factory = lambda _, _mdl=model_phase, _ldr=loader_phase: ResidualsModule(
        [_mdl], _ldr, device
    )
    cfg = LMConfig(
        verbose=True,
        iter_info=10,
        LM_strategy="direct_solve",
        max_iter=phase_max_iter,
        chisq_tol=1e-20,
        max_lam_at_cap_rejects=max_lam_cap_rejects,
    )
    opt = Predictive_LM_Optimizer(model_phase.parameters(), [resmods_factory], cfg=cfg)

    print(f"\nPhase {i_phase + 1}/{len(step_schedule)}: train horizon={k_phase}")
    print(f"  Val MSE before phase: {mse_before:.3e}")
    phase_halted = False
    for epoch in range(phase_max_iter):
        _loss_train, _ = opt.step()
        if opt.state.get("halt", False):
            print(f"  Halted at phase iter {epoch}")
            phase_halted = True
            break

    with torch.no_grad():
        z_val_pred = model_phase(z0_val)
        mse_phase = ((z_val_pred - zT_val_by_steps[k_phase]) ** 2).mean().item()
        print(f"  Val MSE after phase:  {mse_phase:.3e}")

    accepted = (
        math.isfinite(mse_phase) and (mse_phase <= phase_accept_ratio * max(mse_before, 1e-30))
    )
    if accepted:
        accepted_steps = k_phase
        print("  Phase accepted.")
    else:
        restore_state(pot, param_snapshot)
        print(
            f"  Phase rejected (MSE worsened beyond ratio {phase_accept_ratio}); "
            "restored previous parameters."
        )
        break
    if not phase_halted:
        print(f"  Reached max phase iterations ({phase_max_iter})")

effective_steps = accepted_steps
if effective_steps < N_steps:
    print(
        f"\nRequested GRAV_STEPS={N_steps}, but training remained stable up to "
        f"{effective_steps}. Using {effective_steps} for final validation."
    )
model = make_chain_model(effective_steps)

print("=" * 60)
print("Optimization complete!")

# ══════════════════════════════════════════════════════════════════════════════
# 5. Validation
# ══════════════════════════════════════════════════════════════════════════════
with torch.no_grad():
    z_pred_val = model(z0_val)
    state_mse = ((z_pred_val - zT_val_by_steps[effective_steps]) ** 2).mean().item()
    state_rel = (
        torch.norm(z_pred_val - zT_val_by_steps[effective_steps], dim=1)
        / (torch.norm(zT_val_by_steps[effective_steps], dim=1) + 1e-12)
    ).mean().item()

force_mse, force_rel, V_centered_mse = fit_force_diagnostics(pot)

roll_B = min(256, N_val)
z0_roll = z0_val[:roll_B]
tr_true = rollout_true(z0_roll, rollout_steps)
tr_pred = rollout_model(one_step_model, z0_roll, rollout_steps)

traj_mse = ((tr_pred - tr_true) ** 2).mean().item()
traj_rel = (
    torch.norm(tr_pred - tr_true, dim=-1) / (torch.norm(tr_true, dim=-1) + 1e-12)
).mean().item()

E_true = kepler_energy(tr_true)
E_pred = kepler_energy(tr_pred)
E_true_drift = E_true - E_true[:, :1]
E_pred_drift = E_pred - E_pred[:, :1]
E_true_drift_rms = torch.sqrt((E_true_drift.square()).mean()).item()
E_pred_drift_rms = torch.sqrt((E_pred_drift.square()).mean()).item()

print("\nValidation summary")
print("-" * 60)
print(f"Final-state MSE ({effective_steps} steps): {state_mse:.3e}")
print(f"Final-state relative L2 mean:      {state_rel:.3e}")
print(f"Force MSE on random points:        {force_mse:.3e}")
print(f"Force relative L2 mean:            {force_rel:.3e}")
print(f"Centered potential MSE:            {V_centered_mse:.3e}")
print(f"Rollout trajectory MSE ({rollout_steps} steps): {traj_mse:.3e}")
print(f"Rollout relative L2 mean:                  {traj_rel:.3e}")
print(f"True energy-drift RMS:              {E_true_drift_rms:.3e}")
print(f"Pred energy-drift RMS:              {E_pred_drift_rms:.3e}")

# ══════════════════════════════════════════════════════════════════════════════
# 6. Optional diagnostic plot
# ══════════════════════════════════════════════════════════════════════════════
if plt is None:
    print(f"Plot skipped: matplotlib unavailable ({PLOT_IMPORT_ERROR})")
else:
    # Plot over a longer horizon than batch metrics so users can see
    # a substantial part of the orbit even when validation rollout_steps is short.
    z0_plot = z0_val[:1]
    r0 = torch.sqrt((z0_plot[0, :2] ** 2).sum()).item()
    T_orbit = 2.0 * math.pi * math.sqrt((r0 ** 3) / max(G_true, 1e-12))
    plot_steps = int(math.ceil((plot_orbits * T_orbit) / dt_model))
    plot_steps = max(plot_steps, rollout_steps)
    if plot_steps_cap > 0:
        plot_steps = min(plot_steps, plot_steps_cap)

    tr_true_plot = rollout_true(z0_plot, plot_steps)
    tr_pred_plot = rollout_model(one_step_model, z0_plot, plot_steps)
    print(
        f"Plot horizon: steps={plot_steps}, physical time={plot_steps * dt_model:.3f}, "
        f"~{(plot_steps * dt_model) / max(T_orbit, 1e-12):.2f} orbit(s)"
    )

    x_true = tr_true_plot[0, :, 0].detach().cpu().numpy()
    y_true = tr_true_plot[0, :, 1].detach().cpu().numpy()
    x_pred = tr_pred_plot[0, :, 0].detach().cpu().numpy()
    y_pred = tr_pred_plot[0, :, 1].detach().cpu().numpy()

    r_grid = torch.linspace(r_min, r_max, 120, dtype=torch.float64, device=device)
    a_r_pred, a_r_std = radial_force_profile(pot, r_grid)
    a_r_true = G_true / (r_grid * r_grid)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    axes[0].plot(x_true, y_true, color="#0b3c5d", linewidth=2.0, label="True orbit")
    axes[0].plot(x_pred, y_pred, color="#e76f51", linestyle="--", linewidth=2.0, label="Pred orbit")
    axes[0].set_aspect("equal", adjustable="box")
    axes[0].set_title(f"Rollout Orbit (one sample, {plot_steps} steps)")
    axes[0].set_xlabel("x")
    axes[0].set_ylabel("y")
    axes[0].grid(alpha=0.25)
    axes[0].legend()

    rg = r_grid.detach().cpu().numpy()
    ar_t = a_r_true.detach().cpu().numpy()
    ar_p = a_r_pred.detach().cpu().numpy()
    ar_s = a_r_std.detach().cpu().numpy()

    axes[1].plot(rg, ar_t, color="#0b3c5d", linewidth=2.2, label="True |a_r| = G/r^2")
    axes[1].plot(rg, ar_p, color="#e76f51", linestyle="--", linewidth=2.0, label="Learned mean |a_r|")
    axes[1].fill_between(
        rg,
        ar_p - ar_s,
        ar_p + ar_s,
        color="#e76f51",
        alpha=0.18,
        label="Angular std",
    )
    axes[1].set_title("Radial Force Profile")
    axes[1].set_xlabel("r")
    axes[1].set_ylabel("|a_r|")
    axes[1].grid(alpha=0.25)
    axes[1].legend()

    fig.suptitle(
        (
            f"grav_pot diagnostics | effective_steps={effective_steps}, "
            f"force_rel={force_rel:.2e}, rollout_rel={traj_rel:.2e}"
        ),
        fontsize=11,
    )
    out_dir = os.path.dirname(plot_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    fig.savefig(plot_path, dpi=160)
    print(f"Saved diagnostics plot: {plot_path}")

    if show_plot:
        plt.show()
    else:
        plt.close(fig)
