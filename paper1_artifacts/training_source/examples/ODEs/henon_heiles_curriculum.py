# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""
Henon-Heiles dynamics with curriculum learning in DynamicsStageSequentialAdaptor.

This refreshed example focuses on robust training and diagnostics:
- learn V(q) from trajectory supervision
- multi-step prefix curriculum with per-phase validation rollback
- report endpoint, rollout, force-field, and energy-drift quality
- visualize orbit overlays, Poincare section, and potential mismatch
"""

import math
import os
import sys

import torch
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

import nestynet
from nestynet.adaptors import SegmentedAdaptor
from nestynet.adaptors.dynamics_adaptors import DynamicsStageSequentialAdaptor as DSSA
from nestynet.adaptors.integration_adaptors import LeapfrogStepAdaptor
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


def getenv_str(name, default):
    return str(os.environ.get(name, default))


# ============================================================================
# 0. Presets and configuration
# ============================================================================
def preset_easy():
    return dict(
        dt_model=4e-3,
        dt_data=8e-5,
        steps=16,
        E=1.0 / 12.0,
        lam=1.0,
        num_segments=16,
        model_scale=0.10,
        N_train=1024,
        N_val=256,
        batch_size=1024,
        phase_max_iter=100,
        rollout_steps=100,
        poincare_steps=2500,
        poincare_batch=192,
    )


def preset_medium():
    return dict(
        dt_model=7e-3,
        dt_data=1.0e-4,
        steps=24,
        E=0.10,
        lam=1.0,
        num_segments=10,
        model_scale=0.10,
        N_train=1280,
        N_val=320,
        batch_size=1280,
        phase_max_iter=120,
        rollout_steps=120,
        poincare_steps=3000,
        poincare_batch=224,
    )


def preset_hard():
    return dict(
        dt_model=1.0e-2,
        dt_data=1.2e-4,
        steps=40,
        E=0.125,
        lam=1.0,
        num_segments=12,
        model_scale=0.10,
        N_train=1536,
        N_val=384,
        batch_size=1536,
        phase_max_iter=140,
        rollout_steps=150,
        poincare_steps=3600,
        poincare_batch=256,
    )


PRESETS = {
    "easy": preset_easy,
    "medium": preset_medium,
    "hard": preset_hard,
}

preset_name = getenv_str("HH_PRESET", "easy").strip().lower()
if preset_name not in PRESETS:
    raise ValueError(f"Unsupported HH_PRESET='{preset_name}'. Choose from {sorted(PRESETS.keys())}.")

D = PRESETS[preset_name]()

lam_true = getenv_float("HH_LAM", D["lam"])
energy_shell = getenv_float("HH_E", D["E"])
dt_data = getenv_float("HH_DT_DATA", D["dt_data"])
dt_model = getenv_float("HH_DT_MODEL", D["dt_model"])
N_steps = getenv_int("HH_STEPS", D["steps"])
num_segments = getenv_int("HH_NUM_SEGMENTS", D["num_segments"])
model_scale = getenv_float("HH_MODEL_SCALE", D["model_scale"])
N_train = getenv_int("HH_NTRAIN", D["N_train"])
N_val = getenv_int("HH_NVAL", D["N_val"])
batch_size = getenv_int("HH_BATCH_SIZE", min(N_train, D["batch_size"]))
phase_max_iter = getenv_int("HH_PHASE_MAX_ITER", D["phase_max_iter"])
phase_accept_ratio = getenv_float("HH_PHASE_ACCEPT_RATIO", 1.5)
phase_patience = getenv_int("HH_PHASE_PATIENCE", max(10, phase_max_iter // 4))
phase_min_iter = getenv_int("HH_PHASE_MIN_ITER", max(20, phase_patience))
max_lam_cap_rejects = getenv_int("HH_MAX_LAM_CAP_REJECTS", 60)
rollout_steps = getenv_int("HH_ROLLOUT_STEPS", D["rollout_steps"])
poincare_steps = getenv_int("HH_POINCARE_STEPS", D["poincare_steps"])
poincare_batch = getenv_int("HH_POINCARE_BATCH", D["poincare_batch"])
plot_orbits = getenv_float("HH_PLOT_ORBITS", 0.35)
plot_steps_cap = getenv_int("HH_PLOT_STEPS_CAP", 6000)
plot_select_mode = getenv_str("HH_PLOT_SELECT_MODE", "representative").strip().lower()
plot_select_best_legacy = getenv_str("HH_PLOT_SELECT_BEST", "").strip()
plot_pool_size = getenv_int("HH_PLOT_POOL_SIZE", 512)
plot_select_steps = getenv_int("HH_PLOT_SELECT_STEPS", 96)
plot_grid_n = getenv_int("HH_PLOT_GRID_N", 121)
plot_margin = getenv_float("HH_PLOT_MARGIN", 0.20)
seed_model = getenv_int("HH_SEED_MODEL", 21)
seed_data = getenv_int("HH_SEED_DATA", 42)
step_schedule_env = getenv_str("HH_STEP_SCHEDULE", "")
loss_mode = getenv_str("HH_LOSS_MODE", "prefix").strip().lower()
use_zero_anchor_model = getenv_str("HH_USE_G_ZERO_ANCHOR", "1") == "1"
g_model_name = "G_Model_ZeroAtOrigin" if use_zero_anchor_model else "G_Model"
learn_residual = getenv_str("HH_LEARN_RESIDUAL", "1") == "1"
plot_path = getenv_str(
    "HH_PLOT_PATH", os.path.join(os.path.dirname(__file__), "henon_heiles_diagnostics.png")
)
show_plot = getenv_str("HH_SHOW_PLOT", "0") == "1"

if dt_model <= 0.0 or dt_data <= 0.0:
    raise ValueError("HH_DT_MODEL and HH_DT_DATA must be > 0.")
if N_steps < 2:
    raise ValueError("HH_STEPS must be >= 2.")
if energy_shell <= 0.0:
    raise ValueError("HH_E must be > 0.")
if phase_accept_ratio <= 0.0:
    raise ValueError("HH_PHASE_ACCEPT_RATIO must be > 0.")
if phase_patience < 1:
    raise ValueError("HH_PHASE_PATIENCE must be >= 1.")
if phase_min_iter < 1:
    raise ValueError("HH_PHASE_MIN_ITER must be >= 1.")
if poincare_steps < 2:
    raise ValueError("HH_POINCARE_STEPS must be >= 2.")
if poincare_batch < 1:
    raise ValueError("HH_POINCARE_BATCH must be >= 1.")
if plot_pool_size < 3:
    raise ValueError("HH_PLOT_POOL_SIZE must be >= 3.")
if plot_select_steps < 0:
    raise ValueError("HH_PLOT_SELECT_STEPS must be >= 0.")
if plot_grid_n < 21:
    raise ValueError("HH_PLOT_GRID_N must be >= 21.")
if loss_mode not in {"prefix", "terminal"}:
    raise ValueError("HH_LOSS_MODE must be 'prefix' or 'terminal'.")
if plot_select_best_legacy in {"0", "1"}:
    # Backward compatibility with previous boolean switch.
    plot_select_mode = "best" if plot_select_best_legacy == "1" else "none"
if plot_select_mode == "quantile":
    plot_select_mode = "representative"
if plot_select_mode not in {"representative", "best", "random", "none"}:
    raise ValueError("HH_PLOT_SELECT_MODE must be one of: representative, best, random, none.")

teacher_sub_steps = max(1, int(round(dt_model / dt_data)))


def make_step_schedule(final_steps, schedule_env):
    if schedule_env.strip():
        vals = [int(s.strip()) for s in schedule_env.split(",") if s.strip()]
        if not vals:
            raise ValueError("HH_STEP_SCHEDULE was provided but empty after parsing.")
        vals = sorted(set(vals))
        if vals[-1] != final_steps:
            vals.append(final_steps)
        return vals

    sched = [1]
    k = 1
    while k < final_steps:
        k = min(final_steps, 2 * k)
        if k != sched[-1]:
            sched.append(k)
    return sched


step_schedule = make_step_schedule(N_steps, step_schedule_env)
if step_schedule[0] != 1:
    step_schedule = [1] + step_schedule
if step_schedule[-1] != N_steps:
    step_schedule.append(N_steps)
step_schedule = sorted(set(step_schedule))

print(f"Using device: {device}")
print("-" * 72)
print("Henon-Heiles Curriculum Demo")
print(f"Preset = {preset_name}")
print(f"True Hamiltonian: H = 0.5*(px^2 + py^2) + V(x,y), lam={lam_true}")
print("V(x,y) = 0.5*(x^2+y^2) + lam*(x^2*y - y^3/3)")
print(f"Energy shell E = {energy_shell}")
print(f"dt_model = {dt_model}, teacher sub-steps = {teacher_sub_steps}")
print(f"N_steps = {N_steps}, step curriculum = {step_schedule}")
print(f"loss_mode = {loss_mode}")
print(f"num_segments = {num_segments}, model_scale = {model_scale}")
print(f"base potential model = {g_model_name}")
print(f"learn residual on top of fixed harmonic term = {learn_residual}")
print(f"N_train = {N_train}, N_val = {N_val}, batch_size = {batch_size}")
print(
    f"phase_max_iter = {phase_max_iter}, phase_patience = {phase_patience}, "
    f"phase_min_iter = {phase_min_iter}, "
    f"phase_accept_ratio = {phase_accept_ratio}"
)
print(f"rollout_steps = {rollout_steps}, poincare_steps = {poincare_steps}, poincare_batch = {poincare_batch}")
print(
    f"plot_orbits = {plot_orbits}, plot_steps_cap = {plot_steps_cap}, "
    f"plot_select_mode = {plot_select_mode}, plot_pool_size = {plot_pool_size}, "
    f"plot_select_steps = {plot_select_steps}"
)
print("-" * 72)


# ============================================================================
# 1. True Henon-Heiles dynamics
# ============================================================================
def hh_potential(q, lam=1.0):
    x = q[..., 0]
    y = q[..., 1]
    return 0.5 * (x * x + y * y) + lam * (x * x * y - (y**3) / 3.0)


def hh_gradV(q, lam=1.0):
    x = q[..., 0]
    y = q[..., 1]
    dVdx = x + 2.0 * lam * x * y
    dVdy = y + lam * (x * x - y * y)
    return torch.stack((dVdx, dVdy), dim=-1)


def hh_force(q, lam=1.0):
    return -hh_gradV(q, lam=lam)


# 4th-order symmetric composition (for teacher integration)
COEF = [
    0.5153528374311229364,
    -0.085782019412973646,
    0.4415830236164665242,
    0.1288461583653841854,
]


def propagate_true(z, dt, sub):
    h = dt / float(sub)
    z = z.clone()
    for _ in range(sub):
        for c in COEF:
            q = z[..., :2]
            p = z[..., 2:]
            p = p + 0.5 * c * h * hh_force(q, lam=lam_true)
            q = q + c * h * p
            p = p + 0.5 * c * h * hh_force(q, lam=lam_true)
            z = torch.cat((q, p), dim=-1)
    return z


def teacher_rollout(z0, dt, n_steps, n_sub):
    z = z0.clone()
    seq = []
    for _ in range(n_steps):
        z = propagate_true(z, dt, n_sub)
        seq.append(z.clone())
    return torch.stack(seq, dim=1)  # [B, K, 4]


@torch.no_grad()
def rollout_true(z0, n_steps):
    z = z0.clone()
    seq = [z.clone()]
    for _ in range(n_steps):
        z = propagate_true(z, dt_model, teacher_sub_steps)
        seq.append(z.clone())
    return torch.stack(seq, dim=1)  # [B, K+1, 4]


def sample_ic(N, E, lam=1.0):
    """Sample initial conditions on the energy shell H=E via rejection sampling."""
    N = int(N)
    rmax = math.sqrt(max(2.0 * E, 1e-12))
    out = torch.empty(N, 4, dtype=torch.float64, device=device)
    n = 0

    while n < N:
        k = min(N - n, max(256, N - n))
        u = torch.rand(k, dtype=torch.float64, device=device)
        r = rmax * torch.sqrt(u)
        th = 2.0 * math.pi * torch.rand(k, dtype=torch.float64, device=device)
        q = torch.stack((r * torch.cos(th), r * torch.sin(th)), dim=-1)

        V = hh_potential(q, lam=lam)
        ok = V <= E
        if not ok.any():
            continue

        q_ok = q[ok]
        K_left = E - hh_potential(q_ok, lam=lam)
        p_mag = torch.sqrt((2.0 * K_left).clamp_min(0.0))
        thp = 2.0 * math.pi * torch.rand(q_ok.size(0), dtype=torch.float64, device=device)
        p = torch.stack((p_mag * torch.cos(thp), p_mag * torch.sin(thp)), dim=-1)

        m = min(q_ok.size(0), N - n)
        out[n : n + m, :2] = q_ok[:m]
        out[n : n + m, 2:] = p[:m]
        n += m

    return out


def hamiltonian(z, lam=1.0):
    q = z[..., :2]
    p = z[..., 2:]
    T = 0.5 * (p * p).sum(dim=-1)
    V = hh_potential(q, lam=lam)
    return T + V


def clone_state(module):
    return {k: v.detach().clone() for k, v in module.state_dict().items()}


def restore_state(module, snapshot):
    # Some NestyNet internals materialize fit-parameter tensors lazily.
    module.load_state_dict(snapshot, strict=False)


class HHResidualPotentialAdaptor(torch.nn.Module):
    """
    V(q) = 0.5 * ||q||^2 + V_res(q), where V_res is learned.
    This bakes in the known harmonic baseline and lets the model focus on
    the anharmonic Henon-Heiles residual.
    """

    def __init__(self, residual_provider):
        super().__init__()
        self.residual = residual_provider
        self.pot = residual_provider  # helps adaptor traversal find SegmentedAdaptor
        self.segments = getattr(residual_provider, "segments", None)

    def num_parameters(self):
        return int(self.residual.num_parameters())

    def parameters(self, *a, **k):
        return self.residual.parameters(*a, **k)

    def named_parameters(self, *a, **k):
        return self.residual.named_parameters(*a, **k)

    def named_buffers(self, *a, **k):
        return self.residual.named_buffers(*a, **k)

    def blocks(self, *a, **k):
        for blk in self.residual.blocks(*a, **k):
            out = dict(blk)
            out["owner"] = id(self)
            yield out

    def pre_block(self, theta, **kw):
        if hasattr(self.residual, "pre_block"):
            return self.residual.pre_block(theta, **kw)
        return None

    @staticmethod
    def _harmonic_value(q):
        return 0.5 * (q * q).sum(dim=1, keepdim=True)

    @staticmethod
    def _harmonic_grad(q):
        return q

    @staticmethod
    def _harmonic_hessian(q):
        B, d = q.shape
        I = torch.eye(d, dtype=q.dtype, device=q.device).unsqueeze(0).expand(B, d, d)
        return I

    @staticmethod
    def _q_from_cache_or_x(cache_or_x):
        if isinstance(cache_or_x, dict):
            if "_hh_q" in cache_or_x:
                return cache_or_x["_hh_q"]
            if "x" in cache_or_x:
                return cache_or_x["x"]
            raise KeyError("Expected '_hh_q' or 'x' in cache.")
        return cache_or_x

    def forward(self, cache_or_x):
        q = self._q_from_cache_or_x(cache_or_x)
        if isinstance(cache_or_x, dict):
            if "_hh_f" not in cache_or_x:
                f_res = self.residual(cache_or_x)
                cache_or_x["_hh_f"] = f_res + self._harmonic_value(q)
            return cache_or_x["_hh_f"]
        return self.residual(q) + self._harmonic_value(q)

    def build_cache(self, data, **kw):
        c = self.residual.build_cache(data, **kw)
        q = c["x"] if isinstance(c, dict) and "x" in c else data[0]
        c["_hh_q"] = q
        c["_hh_f"] = c["f"] + self._harmonic_value(q)
        c["f"] = c["_hh_f"]
        return c

    def grad(self, cache_or_x):
        q = self._q_from_cache_or_x(cache_or_x)
        g_res = self.residual.grad(cache_or_x)
        if g_res.ndim == 3 and g_res.shape[1] == 1:
            return g_res + self._harmonic_grad(q).unsqueeze(1)
        if g_res.ndim == 2:
            return g_res + self._harmonic_grad(q)
        raise ValueError(f"Unexpected grad shape {tuple(g_res.shape)}")

    def grad_grad(self, cache_or_x):
        q = self._q_from_cache_or_x(cache_or_x)
        H_res = self.residual.grad_grad(cache_or_x)
        H0 = self._harmonic_hessian(q)
        if H_res.ndim == 4 and H_res.shape[1] == 1:
            return H_res + H0.unsqueeze(1)
        if H_res.ndim == 3:
            return H_res + H0
        raise ValueError(f"Unexpected Hessian shape {tuple(H_res.shape)}")

    def grad_analytic_jacobian(self, x, segments=None):
        seg = self.segments if segments is None else segments
        return self.residual.grad_analytic_jacobian(x, seg)

    # Parameter-space derivatives of fixed harmonic term are zero, so delegate.
    def jvp(self, cache, v, out_dim=None):
        return self.residual.jvp(cache, v, out_dim=out_dim)

    def vjp(self, cache, w, out_dim=None):
        return self.residual.vjp(cache, w, out_dim=out_dim)

    def hvp(self, cache, v, out_dim=None):
        return self.residual.hvp(cache, v, out_dim=out_dim)

    def diag(self, cache, out_dim=None):
        return self.residual.diag(cache, out_dim=out_dim)

    def dense(self, cache, out_dim=None):
        return self.residual.dense(cache, out_dim=out_dim)


# ============================================================================
# 2. Model construction and helpers
# ============================================================================
def make_model_and_potential():
    torch.manual_seed(seed_model)
    net = nestynet.nets.NestyNet_Model(
        g_model_name,
        Nout_size=1,
        Nx_size=2,
        num_segments=num_segments,
        model_scale=model_scale,
        dtype=torch.float64,
        device=device,
    ).to(device)
    pot_res = SegmentedAdaptor(net, segments=torch.arange(num_segments, device=device))
    pot = HHResidualPotentialAdaptor(pot_res) if learn_residual else pot_res
    stages = [LeapfrogStepAdaptor(pot, dt_model, trainable=(i == 0)) for i in range(N_steps)]
    model = DSSA(*stages, loss_mode=loss_mode).to(device)
    model.set_loss_mode(loss_mode)
    model.set_active_steps(N_steps)

    with torch.no_grad():
        for p in model.parameters():
            if p.dtype.is_floating_point:
                p.add_(1e-8 * torch.randn_like(p))

    return model, pot


def prefix_residual_mse(model, z0, y_seq):
    with torch.no_grad():
        cache = model.build_cache((z0, y_seq))
        r = model.residuals(cache)
        return (r * r).mean().item()


def phase_targets(y_seq):
    if loss_mode == "prefix":
        return y_seq
    return y_seq[:, -1, :]


@torch.no_grad()
def rollout_model_one_step(model, z0, n_steps):
    prev_active = getattr(model, "_N_active", None)
    model.set_active_steps(1)
    z = z0.clone()
    seq = [z.clone()]
    for _ in range(n_steps):
        z = model(z)
        seq.append(z.clone())
    if prev_active is not None:
        model.set_active_steps(prev_active)
    return torch.stack(seq, dim=1)


@torch.no_grad()
def choose_overlay_ics(model, n_plot, n_pool, n_steps, E_plot, select_steps, mode):
    z0_pool = sample_ic(n_pool, E_plot, lam=lam_true)
    tr_true_pool = rollout_true(z0_pool, n_steps)
    tr_pred_pool = rollout_model_one_step(model, z0_pool, n_steps)
    sel = int(select_steps)
    if sel <= 0:
        sel = max(1, n_steps // 2)
    sel = min(sel, n_steps)
    rel = (
        torch.norm(tr_pred_pool[:, : sel + 1, :] - tr_true_pool[:, : sel + 1, :], dim=-1)
        / (torch.norm(tr_true_pool[:, : sel + 1, :], dim=-1) + 1e-12)
    ).mean(dim=1)
    order = torch.argsort(rel)

    if mode == "best":
        chosen = order[:n_plot]
    elif mode == "random":
        chosen = torch.randperm(n_pool, device=rel.device)[:n_plot]
    else:
        quantiles = torch.linspace(0.2, 0.8, n_plot, device=rel.device)
        q_idx = torch.clamp((quantiles * float(n_pool - 1)).round().long(), 0, n_pool - 1)
        chosen = order[q_idx]

    rank = torch.empty_like(order)
    rank[order] = torch.arange(n_pool, device=order.device)
    pct = rank[chosen].to(torch.float64) / float(max(1, n_pool - 1))
    return z0_pool[chosen], rel[chosen], rel, sel, pct


def _grad_to_vec(g):
    if g.ndim == 3 and g.shape[1] == 1:
        return g[:, 0, :]
    if g.ndim == 2:
        return g
    raise ValueError(f"Unexpected gradient shape {tuple(g.shape)}")


def fit_force_diagnostics(pot_provider, E_diag, n_points=4096):
    z = sample_ic(n_points, E_diag, lam=lam_true)
    q = z[:, :2]

    with torch.no_grad():
        dV_pred = _grad_to_vec(pot_provider.grad(q))
        F_pred = -dV_pred
        F_true = hh_force(q, lam=lam_true)

        force_mse = ((F_pred - F_true) ** 2).mean().item()
        force_rel = (
            torch.norm(F_pred - F_true, dim=1) / (torch.norm(F_true, dim=1) + 1e-12)
        ).mean().item()

        V_true = hh_potential(q, lam=lam_true)
        V_pred = pot_provider(q).squeeze(-1)
        V_centered_mse = (
            ((V_pred - V_pred.mean()) - (V_true - V_true.mean())) ** 2
        ).mean().item()

    return force_mse, force_rel, V_centered_mse


@torch.no_grad()
def poincare_section_model(model, z0, n_steps):
    prev_active = getattr(model, "_N_active", None)
    model.set_active_steps(1)

    z = z0.clone()
    hits = []
    for _ in range(n_steps):
        z_prev = z.clone()
        z = model(z)
        y_prev = z_prev[:, 1]
        y_curr = z[:, 1]
        mask = (y_prev < 0.0) & (y_curr >= 0.0) & (z[:, 3] > 0.0)
        if mask.any():
            a = y_prev[mask]
            b = y_curr[mask]
            w = (-a) / (b - a + 1e-12)
            x_cross = (1.0 - w) * z_prev[mask, 0] + w * z[mask, 0]
            px_cross = (1.0 - w) * z_prev[mask, 2] + w * z[mask, 2]
            hits.append(torch.stack((x_cross, px_cross), dim=-1))

    if prev_active is not None:
        model.set_active_steps(prev_active)

    if hits:
        return torch.cat(hits, dim=0)
    return torch.empty(0, 2, dtype=torch.float64, device=device)


@torch.no_grad()
def poincare_section_true(z0, n_steps):
    z = z0.clone()
    hits = []
    for _ in range(n_steps):
        z_prev = z.clone()
        z = propagate_true(z, dt_model, teacher_sub_steps)
        y_prev = z_prev[:, 1]
        y_curr = z[:, 1]
        mask = (y_prev < 0.0) & (y_curr >= 0.0) & (z[:, 3] > 0.0)
        if mask.any():
            a = y_prev[mask]
            b = y_curr[mask]
            w = (-a) / (b - a + 1e-12)
            x_cross = (1.0 - w) * z_prev[mask, 0] + w * z[mask, 0]
            px_cross = (1.0 - w) * z_prev[mask, 2] + w * z[mask, 2]
            hits.append(torch.stack((x_cross, px_cross), dim=-1))

    if hits:
        return torch.cat(hits, dim=0)
    return torch.empty(0, 2, dtype=torch.float64, device=device)


@torch.no_grad()
def potential_grid_eval(pot_provider, q_lim, n_grid):
    xs = torch.linspace(-q_lim, q_lim, n_grid, dtype=torch.float64, device=device)
    ys = torch.linspace(-q_lim, q_lim, n_grid, dtype=torch.float64, device=device)
    X, Y = torch.meshgrid(xs, ys, indexing="xy")
    q = torch.stack((X.reshape(-1), Y.reshape(-1)), dim=-1)

    V_true = hh_potential(q, lam=lam_true).reshape(n_grid, n_grid)
    V_pred = pot_provider(q).squeeze(-1).reshape(n_grid, n_grid)
    dV = V_pred - V_true
    return X, Y, V_true, V_pred, dV


# ============================================================================
# 3. Main: train and diagnose
# ============================================================================
def main():
    model, pot = make_model_and_potential()
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total trainable parameters: {total_params}")
    print(f"Model: {model}")
    print("-" * 72)

    torch.manual_seed(seed_data)
    z0_train = sample_ic(N_train, energy_shell, lam=lam_true)
    z0_val = sample_ic(N_val, energy_shell, lam=lam_true)
    y_train_by_steps = {
        k: teacher_rollout(z0_train, dt_model, k, n_sub=teacher_sub_steps) for k in step_schedule
    }
    y_val_by_steps = {
        k: teacher_rollout(z0_val, dt_model, k, n_sub=teacher_sub_steps) for k in step_schedule
    }

    q_data_max = max(
        z0_train[:, :2].abs().max().item(),
        z0_val[:, :2].abs().max().item(),
    )
    q_plot_lim = (1.0 + plot_margin) * q_data_max

    print(
        f"Train z0 shape: {z0_train.shape}, final target shape: {y_train_by_steps[N_steps].shape}"
    )
    print(
        f"Val z0 shape:   {z0_val.shape}, final target shape:   {y_val_by_steps[N_steps].shape}"
    )
    print(f"Potential-map plot limit q_lim = {q_plot_lim:.3f}")
    print("-" * 72)

    print(f"Starting {loss_mode} curriculum training...")
    print("=" * 72)

    accepted_steps = 1
    for i_phase, k_phase in enumerate(step_schedule):
        model.set_active_steps(k_phase)
        y_val_phase = phase_targets(y_val_by_steps[k_phase])
        mse_before = prefix_residual_mse(model, z0_val, y_val_phase)
        snapshot_start = clone_state(pot)
        snapshot_best = snapshot_start
        mse_best = mse_before
        no_improve = 0

        dl_train = DataLoader(
            TensorDataset(z0_train, phase_targets(y_train_by_steps[k_phase])),
            batch_size=min(batch_size, N_train),
            shuffle=True,
        )
        resmods_factory = lambda _, _dl=dl_train: ResidualsModule([model], _dl, device)
        cfg = LMConfig(
            verbose=True,
            iter_info=10,
            LM_strategy="direct_solve",
            max_iter=phase_max_iter,
            chisq_tol=1e-20,
            max_lam_at_cap_rejects=max_lam_cap_rejects,
            use_rho_with_marquardt=True,
            rho_hi=0.6,
            rho_lo=0.1,
            backtrack_max_tries=10,
        )
        opt = Predictive_LM_Optimizer(model.parameters(), [resmods_factory], cfg=cfg)

        print(f"\nPhase {i_phase + 1}/{len(step_schedule)}: horizon={k_phase}")
        print(f"  Objective val MSE before phase: {mse_before:.3e}")

        phase_halted = False
        for epoch in range(phase_max_iter):
            _loss_train, _ = opt.step()
            mse_epoch = prefix_residual_mse(model, z0_val, y_val_phase)
            improved = math.isfinite(mse_epoch) and mse_epoch < mse_best
            if improved:
                mse_best = mse_epoch
                snapshot_best = clone_state(pot)
                no_improve = 0
            else:
                no_improve += 1

            if opt.state.get("halt", False):
                print(f"  Halted at phase iter {epoch}")
                phase_halted = True
                break
            if (epoch + 1) >= phase_min_iter and no_improve >= phase_patience:
                print(
                    f"  Early stop at phase iter {epoch}: "
                    f"no validation improvement for {phase_patience} steps."
                )
                break

        restore_state(pot, snapshot_best)
        mse_after = prefix_residual_mse(model, z0_val, y_val_phase)
        print(f"  Objective val MSE best in phase: {mse_best:.3e}")
        print(f"  Objective val MSE after phase:  {mse_after:.3e}")

        accepted = (
            math.isfinite(mse_after)
            and mse_after <= phase_accept_ratio * max(mse_before, 1e-30)
        )
        if accepted:
            accepted_steps = k_phase
            print("  Phase accepted.")
        else:
            restore_state(pot, snapshot_start)
            model.set_active_steps(accepted_steps)
            print(
                f"  Phase rejected (ratio>{phase_accept_ratio}); restored previous parameters."
            )
            break

        if not phase_halted:
            print(f"  Reached max phase iterations ({phase_max_iter})")

    effective_steps = accepted_steps
    if effective_steps < N_steps:
        print(f"\nRequested HH_STEPS={N_steps}, stable curriculum reached {effective_steps}.")

    model.set_active_steps(effective_steps)
    print("=" * 72)
    print("Training complete!")

    y_val_seq = y_val_by_steps[effective_steps]
    y_val_final = y_val_seq[:, -1, :]
    with torch.no_grad():
        z_pred_final = model(z0_val)
        state_mse = ((z_pred_final - y_val_final) ** 2).mean().item()
        state_rel = (
            torch.norm(z_pred_final - y_val_final, dim=1)
            / (torch.norm(y_val_final, dim=1) + 1e-12)
        ).mean().item()
    objective_mse = prefix_residual_mse(model, z0_val, phase_targets(y_val_seq))

    force_mse, force_rel, V_centered_mse = fit_force_diagnostics(pot, energy_shell)

    roll_B = min(192, N_val)
    z0_roll = z0_val[:roll_B]
    tr_true = rollout_true(z0_roll, rollout_steps)
    tr_pred = rollout_model_one_step(model, z0_roll, rollout_steps)
    traj_mse = ((tr_pred - tr_true) ** 2).mean().item()
    traj_rel = (
        torch.norm(tr_pred - tr_true, dim=-1) / (torch.norm(tr_true, dim=-1) + 1e-12)
    ).mean().item()

    E_true = hamiltonian(tr_true, lam=lam_true)
    E_pred = hamiltonian(tr_pred, lam=lam_true)
    E_true_drift = E_true - E_true[:, :1]
    E_pred_drift = E_pred - E_pred[:, :1]
    E_true_drift_rms = torch.sqrt((E_true_drift.square()).mean()).item()
    E_pred_drift_rms = torch.sqrt((E_pred_drift.square()).mean()).item()

    print("\nValidation summary")
    print("-" * 72)
    print(f"Final-state MSE ({effective_steps} steps):           {state_mse:.3e}")
    print(f"Final-state relative L2 mean:                      {state_rel:.3e}")
    print(f"{loss_mode.capitalize()} objective MSE ({effective_steps} steps):      {objective_mse:.3e}")
    print(f"Force MSE on random points:                        {force_mse:.3e}")
    print(f"Force relative L2 mean:                            {force_rel:.3e}")
    print(f"Centered potential MSE:                            {V_centered_mse:.3e}")
    print(f"Rollout trajectory MSE ({rollout_steps} steps):        {traj_mse:.3e}")
    print(f"Rollout relative L2 mean:                          {traj_rel:.3e}")
    print(f"True energy-drift RMS:                             {E_true_drift_rms:.3e}")
    print(f"Pred energy-drift RMS:                             {E_pred_drift_rms:.3e}")

    print("\nComputing Poincare sections...")
    z0_poincare = sample_ic(poincare_batch, energy_shell, lam=lam_true)
    P_true = poincare_section_true(z0_poincare, poincare_steps)
    P_pred = poincare_section_model(model, z0_poincare, poincare_steps)
    print(f"Poincare points (true):   {P_true.shape[0]}")
    print(f"Poincare points (learned): {P_pred.shape[0]}")

    approx_period = 2.0 * math.pi
    plot_steps = min(
        plot_steps_cap,
        max(300, int(round(plot_orbits * approx_period / dt_model))),
    )
    t_plot = plot_steps * dt_model
    print(
        f"Plot horizon: steps={plot_steps}, physical time={t_plot:.3f}, "
        f"~{t_plot / approx_period:.2f} linearized orbit(s)"
    )

    n_orbits_plot = 3
    if plot_select_mode != "none":
        z0_plot, rel_sel, rel_pool, sel_steps, pct_sel = choose_overlay_ics(
            model=model,
            n_plot=n_orbits_plot,
            n_pool=max(plot_pool_size, n_orbits_plot),
            n_steps=plot_steps,
            E_plot=energy_shell,
            select_steps=plot_select_steps,
            mode=plot_select_mode,
        )
        tr_true_plot = rollout_true(z0_plot, plot_steps)
        tr_pred_plot = rollout_model_one_step(model, z0_plot, plot_steps)
        print(
            f"Orbit overlay selection mode='{plot_select_mode}' over "
            f"{max(plot_pool_size, n_orbits_plot)} ICs, scored on first {sel_steps} steps."
        )
        print(
            f"Selected rollout-relative errors: "
            f"{', '.join(f'{v:.3e}' for v in rel_sel.tolist())}"
        )
        print(
            f"Selected error percentiles in pool: "
            f"{', '.join(f'{100.0 * p:.1f}%' for p in pct_sel.tolist())}; "
            f"pool median={rel_pool.median().item():.3e}, "
            f"pool 90th={rel_pool.quantile(0.90).item():.3e}"
        )
    else:
        z0_plot = sample_ic(n_orbits_plot, energy_shell, lam=lam_true)
        tr_true_plot = rollout_true(z0_plot, plot_steps)
        tr_pred_plot = rollout_model_one_step(model, z0_plot, plot_steps)

    with torch.no_grad():
        Xg, Yg, Vt, Vp, dV = potential_grid_eval(pot, q_plot_lim, plot_grid_n)

    if plt is None:
        print(f"Plot skipped: matplotlib unavailable ({PLOT_IMPORT_ERROR})")
        return

    fig, axes = plt.subplots(2, 2, figsize=(13, 10))

    # (1) Orbit overlays
    ax = axes[0, 0]
    colors = ["C0", "C1", "C2"]
    for i in range(tr_true_plot.size(0)):
        ax.plot(
            tr_true_plot[i, :, 0].cpu(),
            tr_true_plot[i, :, 1].cpu(),
            "--",
            color=colors[i % len(colors)],
            lw=1.2,
            alpha=0.8,
            label="teacher" if i == 0 else None,
        )
        ax.plot(
            tr_pred_plot[i, :, 0].cpu(),
            tr_pred_plot[i, :, 1].cpu(),
            "-",
            color=colors[i % len(colors)],
            lw=1.2,
            alpha=0.9,
            label="learned" if i == 0 else None,
        )
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title("Orbit Overlay: teacher (--) vs learned (-)")
    ax.axis("equal")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    # (2) Poincare section
    ax = axes[0, 1]
    if P_true.numel() > 0:
        ax.scatter(P_true[:, 0].cpu(), P_true[:, 1].cpu(), s=1, alpha=0.25, label="teacher")
    if P_pred.numel() > 0:
        ax.scatter(P_pred[:, 0].cpu(), P_pred[:, 1].cpu(), s=1, alpha=0.35, label="learned")
    ax.set_xlabel("x (y=0, py>0)")
    ax.set_ylabel("px")
    ax.set_title("Poincare Section")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    # (3) Energy drift envelope
    ax = axes[1, 0]
    t = torch.arange(E_pred_drift.shape[1], dtype=torch.float64).cpu().numpy() * dt_model
    rms_true_t = torch.sqrt((E_true_drift.square()).mean(dim=0)).cpu().numpy()
    rms_pred_t = torch.sqrt((E_pred_drift.square()).mean(dim=0)).cpu().numpy()
    q90_abs_pred = torch.quantile(E_pred_drift.abs(), 0.90, dim=0).cpu().numpy()
    ax.plot(t, rms_true_t, label="true RMS(DeltaH)", lw=1.5)
    ax.plot(t, rms_pred_t, label="learned RMS(DeltaH)", lw=1.5)
    ax.plot(t, q90_abs_pred, label="learned q90(|DeltaH|)", lw=1.2, alpha=0.9)
    ax.set_xlabel("time")
    ax.set_ylabel("energy drift")
    ax.set_title("Energy Drift")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    # (4) Potential mismatch map
    ax = axes[1, 1]
    im = ax.imshow(
        dV.cpu().T,
        origin="lower",
        extent=[-q_plot_lim, q_plot_lim, -q_plot_lim, q_plot_lim],
        cmap="coolwarm",
        aspect="equal",
    )
    cs = ax.contour(
        Xg.cpu(),
        Yg.cpu(),
        Vt.cpu(),
        levels=12,
        colors="k",
        linewidths=0.4,
        alpha=0.5,
    )
    ax.clabel(cs, inline=True, fontsize=6, fmt="%.2f")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title("Potential Error: V_pred - V_true")
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label("DeltaV")

    plt.tight_layout()
    plt.savefig(plot_path, dpi=150)
    print(f"Saved diagnostics to {plot_path}")
    if show_plot:
        plt.show()
    else:
        plt.close(fig)


if __name__ == "__main__":
    main()
